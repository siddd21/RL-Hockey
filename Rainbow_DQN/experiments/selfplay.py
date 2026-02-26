'''
Copilot was used to generate this code with the following prompt

I am training a Rainbow DQN agent in the Hockey environment and need to write a selfplay module train builds an opponent pool.
The opponent pool includes pretrained opponents (SAC, TD3, TD7, Rainbow). 
There should be an evaluation loop that tests agents against each other. 
I want to maintain sampling probabilities of each agent based on their win rate with player in order to sample according to updated probabilities.

This file was then modified and used in train_selfplay_random.py to conduct selfplay with multiple opponents. Some LLM help was used in debugging the selfplay code in train_selfplay_random.py
'''

import numpy as np
import torch
from pathlib import Path
from hockey import hockey_env as h_env
from Rainbow_DQN.rainbow_agent import RainbowAgent
from selfplay_opponents.SAC.SAC import SACAgent
from selfplay_opponents.TD7.TD7agent import TD7Agent
from selfplay_opponents.TD3.TD3agent import TD3Agent
from utils.action_map import action_map
import csv
from omegaconf import OmegaConf
import yaml

def pick_opponent(opponent_probs: dict, rng: np.random.Generator) -> str:
    names = list(opponent_probs.keys())
    probs = np.array([opponent_probs[n] for n in names], dtype=np.float64)
    probs = probs / max(probs.sum(), 1e-12)
    return names[int(rng.choice(len(names), p=probs))]


def load_rainbow_opponent(path: str, obs_dim: int, n_actions: int, device):
    opp = RainbowAgent(obs_dim=obs_dim, n_actions=n_actions, device=device)
    opp.load(path)
    if hasattr(opp, "q_eval"):
        opp.q_eval.eval()
    return opp

def load_sac_opponent(device,ckpt_dir):
    ckpt_dir = Path(ckpt_dir)
    actor_path = ckpt_dir / "actor.pth"
    critic_path = ckpt_dir / "critic.pth"
    env = h_env.HockeyEnv()
    obs_dim = env.reset()[0].shape[0]
    max_action = float(env.action_space.high[0])
    conf = OmegaConf.load("./SAC/config.yaml")
    sac_agent = SACAgent(conf, obs_dim, 4, max_action)
    sac_agent.actor.load_state_dict(torch.load(actor_path, map_location=device))
    sac_agent.critic.load_state_dict(torch.load(critic_path, map_location=device))
    return sac_agent

def load_td3_opponent(device, path):
    env = h_env.HockeyEnv()
    with open("TD3/td3.yaml", "r") as f:
        cfg= yaml.safe_load(f)
    hp = cfg["td3"]
    sp = cfg.get("selfplay", {})
    td3_agent = TD3Agent(
        state_shape=env.observation_space.shape,
        action_shape=(4,),
        env=env,
        max_episode_steps=1000,
        hp=hp,
        noise_type="pink"
    )

    td3_agent.load_models(path)
    td3_agent.actor.eval()
    return td3_agent

def load_td7_opponent(device,path):
    env = h_env.HockeyEnv()

    td7_agent = TD7Agent(
        state_shape=env.observation_space.shape, 
        action_shape=(4,), 
        env=env,
        warmup=10_000,
        max_episode_steps=1000,
        per=True,
        )
    td7_agent.load_models(path)
    td7_agent.actor.eval()

    return td7_agent

def build_opponents(obs_dim: int, n_actions: int, device):
    opponents = {
        "BasicWeak":   {"type": "basic", "weak": True,  "agent": None},
        "BasicStrong": {"type": "basic", "weak": False, "agent": None},

        "SAC_Expert_v1": {"type": "continuous", "agent": load_sac_opponent(device,"./SAC/selfplay_models/selfplay1")},
        "SAC_Expert_v2": {"type": "continuous", "agent": load_sac_opponent(device, "./SAC/selfplay_models/selfplay2")},
        "SAC_Expert_v3": {"type": "continuous", "agent": load_sac_opponent(device,"./SAC/selfplay_models/selfplay3")},
        "SAC_Expert_v4": {"type": "continuous", "agent": load_sac_opponent(device,"./SAC/selfplay_models/selfplay4")},
        "TD7_Expert": {"type": "continuous", "agent": load_td7_opponent(device,"./TD7/TD7_ckpts")},
        # "TD3_brown_Expert": {"type": "continuous", "agent": load_td3_opponent(device,"./TD3/ckpt_to_send/brown_noise")},
        "TD3_pink_Expert": {"type": "continuous", "agent": load_td3_opponent(device,"./TD3/ckpt_to_send/pink_noise")},
        # "TD3_white_Expert": {"type": "continuous", "agent": load_td3_opponent(device,"./TD3/ckpt_to_send/white_noise")},
        
    }
    return opponents

@torch.no_grad()
def eval_vs_opponent(agent: RainbowAgent, opponents: dict, name: str, episodes: int = 20):
    if name not in opponents:
        return np.nan, np.nan

    cfg = opponents[name]
    typ = cfg["type"]

    if typ == "basic":
        env = h_env.HockeyEnv_BasicOpponent(weak_opponent=cfg["weak"])
        is_basic = True
        opp = None
    else:
        env = h_env.HockeyEnv()
        is_basic = False
        opp = cfg["agent"]

    if hasattr(agent, "q_eval"):
        agent.q_eval.eval()

    wins = 0
    rets = []

    for _ in range(episodes):
        obs, _ = env.reset()
        agent.on_episode_reset()
        if not is_basic and opp is not None and hasattr(opp, "on_episode_reset"):
            opp.on_episode_reset()

        done = False
        ep_ret = 0.0
        info = {}

        while not done:
            a1_idx = agent.act(obs, eval_mode=True)
            a1 = np.asarray(action_map[a1_idx], dtype=np.float32)

            if is_basic:
                obs, r, terminated, truncated, info = env.step(a1)
            else:
                obs2 = env.obs_agent_two()

                if typ == "discrete":
                    a2_idx = opp.act(obs2, eval_mode=True)
                    a2 = np.asarray(action_map[a2_idx], dtype=np.float32)
                else:
                    if "TD3" in name or "TD7" in name:
                        a2 = opp.choose_action(obs2)
                    else:
                        a2 = opp.act(obs2)
                    a2 = np.asarray(a2, dtype=np.float32)    

                joint = np.hstack([a1, a2]).astype(np.float32)
                obs, r, terminated, truncated, info = env.step(joint)

            done = terminated or truncated
            ep_ret += float(r)

        rets.append(ep_ret)
        if int(info.get("winner", 0)) == 1:
            wins += 1

    env.close()
    return float(np.mean(rets)), float(wins / max(1, episodes))

def update_adaptive_probs(opponent_probs: dict, stats: dict, floors: dict, adaptive_names: list, alpha: float = 0.7):
    for k in list(opponent_probs.keys()):
        opponent_probs[k] = 0.0

    for k, v in floors.items():
        if k in opponent_probs:
            opponent_probs[k] = float(v)

    remain = 1.0 - sum(opponent_probs.values())
    adaptive = [n for n in adaptive_names if n in opponent_probs]

    if remain <= 1e-12 or len(adaptive) == 0:
        s = max(sum(opponent_probs.values()), 1e-12)
        for k in opponent_probs:
            opponent_probs[k] /= s
        return

    loss_rates = np.array([stats[n]["losses"] / max(1, stats[n]["episodes"]) for n in adaptive], dtype=np.float64)
    raw = loss_rates + 1e-3
    raw = raw / max(raw.sum(), 1e-12)

    uni = np.ones_like(raw) / len(raw)
    mix = alpha * raw + (1.0 - alpha) * uni
    mix = mix / max(mix.sum(), 1e-12)

    for i, n in enumerate(adaptive):
        opponent_probs[n] = float(remain * mix[i])

    s = max(sum(opponent_probs.values()), 1e-12)
    for k in opponent_probs:
        opponent_probs[k] /= s


def evaluate_all_opponents(agent, opponents, phase, step, episodes=20, eval_csv=None):
    results = {}
    rows = []

    for name, cfg in opponents.items():
        ret, wr = eval_vs_opponent(agent, opponents, name, episodes=episodes)
        opp_type = cfg.get("type", "unknown")
        is_snap = int(name.startswith("SelfSnap_"))

        results[name] = {
            "ret": float(ret),
            "wr": float(wr),
            "episodes": int(episodes),
            "type": opp_type,
            "is_snapshot": is_snap,
        }

        if eval_csv is not None:
            rows.append([step, phase, name, opp_type, is_snap, ret, wr, episodes])

    if eval_csv is not None and rows:
        with open(eval_csv, "a", newline="") as f:
            csv.writer(f).writerows(rows)

    return results

