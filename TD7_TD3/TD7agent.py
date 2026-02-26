import os
import numpy as np
import torch
import torch.nn.functional as F

from TD7networks import actorNetwork, criticNetwork, encoder
from replayBuffer import ReplayBuffer
from LAPbuffer import LAPBuffer
from PinkNoise.sb3 import PinkActionNoise, ColoredActionNoise


def LAP_huber(x, min_priority=1.0):
    return torch.where(x < min_priority, 0.5 * x.pow(2), min_priority * x).sum(1).mean()


class TD7Agent:
    def __init__(self, state_shape, action_shape, env, max_episode_steps, per, hp, noise_type=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        activations = {
            "relu": F.relu,
            "elu": F.elu,
            "tanh": torch.tanh,
        }

        if isinstance(hp["enc_activ"], str):
            hp["enc_activ"] = activations[hp["enc_activ"].lower()]
        if isinstance(hp["critic_activ"], str):
            hp["critic_activ"] = activations[hp["critic_activ"].lower()]
        if isinstance(hp["actor_activ"], str):
            hp["actor_activ"] = activations[hp["actor_activ"].lower()]

        self.per = per
        self.hp = hp
        self.warmup = hp["warmup"]
        self.env = env
        self.training_steps = 0
        self.time_step = 0
        self.max_episode_steps = max_episode_steps


        action_dim = action_shape[0] if isinstance(action_shape, tuple) else int(action_shape)

        env_high = np.asarray(env.action_space.high, dtype=np.float32).reshape(-1)
        env_low = np.asarray(env.action_space.low, dtype=np.float32).reshape(-1)

        agent_high = env_high[:action_dim]
        agent_low = env_low[:action_dim]

        self.max_action = torch.tensor(agent_high, dtype=torch.float32, device=self.device)
        self.min_action = torch.tensor(agent_low, dtype=torch.float32, device=self.device)

        # noise
        self.max_action_np = agent_high.astype(np.float32)
        self.min_action_np = agent_low.astype(np.float32)

        if noise_type is None:
            self.noise_type = hp["noise_type"]
        else:
            self.noise_type = noise_type
        self.noise_sigma = hp["exploration_noise"]
        self.rng = np.random.default_rng(hp["seed"])

        if self.noise_type == "pink":
            self.action_noise = PinkActionNoise(
                sigma=self.noise_sigma,
                seq_len=self.max_episode_steps,
                action_dim=action_dim,
                rng=self.rng
            )
        elif self.noise_type == "brown":
            self.action_noise = ColoredActionNoise(
                beta=2,
                sigma=self.noise_sigma,
                seq_len=self.max_episode_steps,
                action_dim=action_dim,
                rng=self.rng
            )
        else:
            self.action_noise = None

        # replay buffer 
        if per:
            self.memory = LAPBuffer(
                hp["buffer_size"],
                state_shape,
                action_shape,
                normalize_actions=True,
                max_action=self.max_action,
            )
        else:
            self.memory = ReplayBuffer(hp["buffer_size"], state_shape, action_shape)

        # networks 
        self.critic1 = criticNetwork(hp["critic_hdim"], state_shape, action_shape,
                                     hp["zs_dim"], hp["critic_activ"]).to(self.device)
        self.critic2 = criticNetwork(hp["critic_hdim"], state_shape, action_shape,
                                     hp["zs_dim"], hp["critic_activ"]).to(self.device)
        self.actor = actorNetwork(hp["actor_hdim"], state_shape, action_shape,
                                  self.max_action, hp["zs_dim"], hp["actor_activ"]).to(self.device)

        self.encoder = encoder(state_shape, action_shape,
                               hp["zs_dim"], hp["enc_hdim"], hp["enc_activ"]).to(self.device)
        self.fixed_encoder = encoder(state_shape, action_shape,
                                     hp["zs_dim"], hp["enc_hdim"], hp["enc_activ"]).to(self.device)

        # targets 
        self.critic1_target = criticNetwork(hp["critic_hdim"], state_shape, action_shape,
                                            hp["zs_dim"], hp["critic_activ"]).to(self.device)
        self.critic2_target = criticNetwork(hp["critic_hdim"], state_shape, action_shape,
                                            hp["zs_dim"], hp["critic_activ"]).to(self.device)
        self.actor_target = actorNetwork(hp["actor_hdim"], state_shape, action_shape,
                                         self.max_action, hp["zs_dim"], hp["actor_activ"]).to(self.device)
        self.fixed_encoder_target = encoder(state_shape, action_shape,
                                            hp["zs_dim"], hp["enc_hdim"], hp["enc_activ"]).to(self.device)

        # copy weights
        self.critic1_target.load_state_dict(self.critic1.state_dict())
        self.critic2_target.load_state_dict(self.critic2.state_dict())
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.fixed_encoder.load_state_dict(self.encoder.state_dict())
        self.fixed_encoder_target.load_state_dict(self.fixed_encoder.state_dict())

        # optimizers 
        self.critic1_optimizer = torch.optim.Adam(self.critic1.parameters(), lr=hp["critic_lr"])
        self.critic2_optimizer = torch.optim.Adam(self.critic2.parameters(), lr=hp["critic_lr"])
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=hp["actor_lr"])
        self.encoder_optimizer = torch.optim.Adam(self.encoder.parameters(), lr=hp["encoder_lr"])

        # value clipping
        self.max = -1e8
        self.min = 1e8
        self.max_target = 0.0
        self.min_target = 0.0

    def choose_action(self, state, evaluate=False):
        with torch.no_grad():
            state = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            zs = self.fixed_encoder.state_encoder(state)
            action = self.actor(state, zs)  # expected in [-1, 1] range before scaling

            if not evaluate:
                if self.noise_type in ("pink", "brown"):
                    noise_np = self.action_noise()
                    noise_np = np.asarray(noise_np, dtype=np.float32).reshape(action.shape[-1])
                    noise = torch.from_numpy(noise_np).to(self.device).unsqueeze(0)  # shape (1, action_dim)
                    action = action + noise
                else:
                    action = action + torch.randn_like(action) * self.noise_sigma

            # keep in normalized action space
            action = action.clamp(-1.0, 1.0)

            # scale to env space (as your code does)
            action = action * self.max_action
            action = torch.max(torch.min(action, self.max_action), self.min_action)

            self.time_step += 1
            return action.squeeze(0).cpu().numpy()

    def remember(self, state, action, reward, new_state, done, source=1):
        self.memory.add_transition(state, action, reward, new_state, done, source)

    def learn(self, update_actor=True):
        self.training_steps += 1

        if self.memory.size < self.hp["batch_size"]:
            return

        state, action, reward, next_state, done, source = \
            self.memory.sample_transitions(self.hp["batch_size"])

        state = torch.tensor(state, dtype=torch.float32).to(self.device)
        action = torch.tensor(action, dtype=torch.float32).to(self.device)
        reward = torch.tensor(reward, dtype=torch.float32).to(self.device)
        next_state = torch.tensor(next_state, dtype=torch.float32).to(self.device)
        done = torch.tensor(done, dtype=torch.float32).to(self.device)

        # encoder update
        with torch.no_grad():
            next_zs = self.encoder.state_encoder(next_state)

        zs = self.encoder.state_encoder(state)
        pred_zs = self.encoder.state_action_encoder(zs, action)
        encoder_loss = F.mse_loss(pred_zs, next_zs)

        self.encoder_optimizer.zero_grad()
        encoder_loss.backward()
        self.encoder_optimizer.step()

        # critic update 
        with torch.no_grad():
            fixed_target_zs = self.fixed_encoder_target.state_encoder(next_state)
            noise = (torch.randn_like(action) * self.hp["target_policy_noise"]) \
                .clamp(-self.hp["noise_clip"], self.hp["noise_clip"])

            next_action = (self.actor_target(next_state, fixed_target_zs) + noise).clamp(-1, 1)

            fixed_target_zsa = self.fixed_encoder_target.state_action_encoder(fixed_target_zs, next_action)

            q1_target = self.critic1_target(next_state, next_action,
                                            fixed_target_zs, fixed_target_zsa)
            q2_target = self.critic2_target(next_state, next_action,
                                            fixed_target_zs, fixed_target_zsa)

            q_target = torch.min(q1_target, q2_target)
            q_target = q_target.clamp(self.min_target, self.max_target)

            reward = reward.view(-1, 1)
            done = done.view(-1, 1)

            target = reward + self.hp["discount"] * (1 - done) * q_target

            self.max = max(self.max, float(target.max()))
            self.min = min(self.min, float(target.min()))

            fixed_zs = self.fixed_encoder.state_encoder(state)
            fixed_zsa = self.fixed_encoder.state_action_encoder(fixed_zs, action)

        q1 = self.critic1(state, action, fixed_zs, fixed_zsa)
        q2 = self.critic2(state, action, fixed_zs, fixed_zsa)

        td1 = (q1 - target).abs()
        td2 = (q2 - target).abs()

        critic_loss = LAP_huber(torch.cat([td1, td2], dim=1),
                                min_priority=self.hp["min_priority"])

        self.critic1_optimizer.zero_grad()
        self.critic2_optimizer.zero_grad()
        critic_loss.backward()
        self.critic1_optimizer.step()
        self.critic2_optimizer.step()

        # LAP update
        if self.per:
            td = torch.cat([td1, td2], dim=1)
            priority = td.max(dim=1)[0]
            priority = priority.clamp(min=self.hp["min_priority"]).pow(self.hp["alpha"])
            self.memory.update_priority(priority)

        # actor update 
        actor_loss_val = None
        if self.training_steps % self.hp["policy_freq"] == 0 and update_actor:
            if np.any(source == 1):
                action_pi = self.actor(state, fixed_zs)
                fixed_zsa_pi = self.fixed_encoder.state_action_encoder(fixed_zs, action_pi)
                Q = self.critic1(state, action_pi, fixed_zs, fixed_zsa_pi)

                actor_loss = -Q.mean()
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                self.actor_optimizer.step()
                actor_loss_val = float(actor_loss.detach().cpu().item())

        # target updates
        if self.training_steps % self.hp["target_update_rate"] == 0:
            self.actor_target.load_state_dict(self.actor.state_dict())
            self.critic1_target.load_state_dict(self.critic1.state_dict())
            self.critic2_target.load_state_dict(self.critic2.state_dict())

            self.fixed_encoder_target.load_state_dict(self.fixed_encoder.state_dict())
            self.fixed_encoder.load_state_dict(self.encoder.state_dict())

            self.max_target = self.max
            self.min_target = self.min

        return {
            "encoder_loss": float(encoder_loss.detach().cpu().item()),
            "critic_loss": float(critic_loss.detach().cpu().item()),
            "actor_loss": actor_loss_val,
        }

    def save_models(self, save_dir="checkpoints"):
        os.makedirs(save_dir, exist_ok=True)
        torch.save(self.actor.state_dict(), os.path.join(save_dir, "actor.pth"))
        torch.save(self.critic1.state_dict(), os.path.join(save_dir, "critic1.pth"))
        torch.save(self.critic2.state_dict(), os.path.join(save_dir, "critic2.pth"))
        torch.save(self.encoder.state_dict(), os.path.join(save_dir, "encoder.pth"))
        torch.save(self.fixed_encoder.state_dict(), os.path.join(save_dir, "fixed_encoder.pth"))

    def load_models(self, load_dir="checkpoints"):
        self.actor.load_state_dict(torch.load(os.path.join(load_dir, "actor.pth"), map_location=self.device))
        self.critic1.load_state_dict(torch.load(os.path.join(load_dir, "critic1.pth"), map_location=self.device))
        self.critic2.load_state_dict(torch.load(os.path.join(load_dir, "critic2.pth"), map_location=self.device))
        self.encoder.load_state_dict(torch.load(os.path.join(load_dir, "encoder.pth"), map_location=self.device))
        self.fixed_encoder.load_state_dict(torch.load(os.path.join(load_dir, "fixed_encoder.pth"), map_location=self.device))

        self.critic1_target.load_state_dict(self.critic1.state_dict())
        self.critic2_target.load_state_dict(self.critic2.state_dict())
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.fixed_encoder_target.load_state_dict(self.fixed_encoder.state_dict())