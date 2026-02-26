import os
import csv
import time
import numpy as np
import torch

from pathlib import Path
from hockey import hockey_env as h_env
from utils.action_map import action_map 
from Rainbow_DQN.rainbow_agent import RainbowAgent
from Rainbow_DQN.rainbow_agent_no_c51 import RainbowAgent as RainbowAgentNoC51
import argparse
from omegaconf import OmegaConf
import random

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def resolve_device(cfg):
    if cfg.device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(cfg.device)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

@torch.no_grad()
def evaluate(env, agent, agent_name,episodes: int = 10):
    agent.q_eval.eval()
    returns = []
    wins = 0
    for _ in range(episodes):
        obs, _ = env.reset()
        if agent_name in ('rainbow', 'rainbow_no_c51'):
            agent.on_episode_reset()
        done = False
        ep_ret = 0.0
        while not done:
            a = agent.act(obs, eval_mode=True)
            #cont_a = env.discrete_to_continous_action(a)
            obs, r, terminated, truncated, info = env.step(action_map[a])
            #obs, r, terminated, truncated, info = env.step(cont_a)
            done = terminated or truncated
            ep_ret += float(r)
        returns.append(ep_ret)
        if info.get("winner", 0) == 1:
            wins += 1
    return float(np.mean(returns)), float(wins / episodes)

def make_agent(cfg, device, n_actions):
    kind = cfg.agent.kind
    obs_dim = cfg.env.obs_dim
    if kind == "rainbow":
        a_cfg = cfg.agent

        agent = RainbowAgent(
            obs_dim=obs_dim,
            n_actions=n_actions,
            device=device,
            gamma=a_cfg.gamma,
            lr=a_cfg.lr,
            n_atoms=a_cfg.n_atoms,
            v_min=a_cfg.v_min,
            v_max=a_cfg.v_max,
            n_steps=a_cfg.n_steps,
            buffer_size=a_cfg.buffer_size,
            batch_size=a_cfg.batch_size,
            per_alpha=a_cfg.per_alpha,
            per_beta=a_cfg.per_beta,
            per_beta_inc=a_cfg.per_beta_inc,
            target_update_freq=a_cfg.target_update_freq,
            use_soft_update=a_cfg.use_soft_update,
            tau=a_cfg.tau,
            grad_clip=a_cfg.grad_clip,
        )

        if getattr(a_cfg, "resume", None) and a_cfg.resume.enabled:
            agent.load(a_cfg.resume.player_ckpt)
        return agent

    elif kind == "rainbow_no_c51":
        a_cfg = cfg.agent

        agent = RainbowAgentNoC51(
            obs_dim=obs_dim,
            n_actions=n_actions,
            device=device,
            gamma=a_cfg.gamma,
            lr=a_cfg.lr,
            n_atoms=a_cfg.n_atoms,
            v_min=a_cfg.v_min,
            v_max=a_cfg.v_max,
            n_steps=a_cfg.n_steps,
            buffer_size=a_cfg.buffer_size,
            batch_size=a_cfg.batch_size,
            per_alpha=a_cfg.per_alpha,
            per_beta=a_cfg.per_beta,
            per_beta_inc=a_cfg.per_beta_inc,
            target_update_freq=a_cfg.target_update_freq,
            use_soft_update=a_cfg.use_soft_update,
            tau=a_cfg.tau,
            grad_clip=a_cfg.grad_clip,
        )

        if getattr(a_cfg, "resume", None) and a_cfg.resume.enabled:
            agent.load(a_cfg.resume.player_ckpt)
        return agent
    

def train(cfg):
    env = h_env.HockeyEnv_BasicOpponent()
    obs_dim = env.observation_space.shape[0]
    n_actions = len(action_map)
    device = resolve_device(cfg)

    agent = make_agent(cfg, device, n_actions)

    rng = np.random.default_rng(cfg.seed)
    
    out_dir = Path(cfg.paths.out_dir)
    ckpt_dir = Path(cfg.paths.ckpt_dir)
    csv_dir = Path(cfg.paths.csv_dir)

    # Create directories
    ensure_dir(out_dir)
    ensure_dir(ckpt_dir)
    ensure_dir(csv_dir)

    train_csv = csv_dir / "train.csv"
    eval_csv = csv_dir / "eval.csv"
    
    total_steps = cfg.train.total_steps
    learn_starts = cfg.train.learn_starts
    save_interval_steps = cfg.train.save_interval_steps

    eval_interval_steps = cfg.eval.interval_steps

    if not train_csv.exists():
        with open(train_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["step", "episode", "ep_return", "ep_len", "loss","win_rate"])
    if not eval_csv.exists():
        with open(eval_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["step", "eval_return_mean", "eval_win_rate"])

    step = 0
    episode = 0
    wins=0
    win_rate=0
    obs, _ = env.reset()

    if cfg.agent.kind in ("rainbow", "rainbow_no_c51"):
        agent.on_episode_reset()
    ep_ret = 0.0
    ep_len = 0
    losses = []

    print(f"Device: {agent.device}, obs_dim={obs_dim}, n_actions={n_actions}")

    while step < total_steps:
        a = agent.act(obs, eval_mode=False)
        #cont_a = env.discrete_to_continous_action(a)
        obs2, r, terminated, truncated, info = env.step(action_map[a])
        #obs2, r, terminated, truncated, info = env.step(cont_a)
        done = terminated or truncated

        agent.store_step(obs, a, r, obs2, done)

        obs = obs2
        ep_ret += float(r)
        ep_len += 1
        step += 1

        loss = None
        if step >= learn_starts:
            loss = agent.learn()
            if loss is not None:
                losses.append(loss)

        if step % eval_interval_steps == 0:
            mean_ret, win_rate = evaluate(env, agent, cfg.agent.kind,episodes=10)
            with open(eval_csv, "a", newline="") as f:
                csv.writer(f).writerow([step, mean_ret, win_rate])
            print(f"[EVAL] step={step}  mean_return={mean_ret:.3f}  win_rate={win_rate:.3f}")

        if step % save_interval_steps == 0:
            path = agent.save(str(ckpt_dir), step)
            print(f"[CKPT] saved {path}")

        if done:
            if info.get('winner', 0) == 1:
                wins += 1
            if episode>0:
                win_rate=round(wins/episode,3)
            avg_loss = float(np.mean(losses)) if losses else 0.0
            with open(train_csv, "a", newline="") as f:
                csv.writer(f).writerow([step, episode, ep_ret, ep_len, avg_loss,win_rate])

            print(f"ep={episode} step={step} ret={ep_ret:.2f} len={ep_len} avg_loss={avg_loss:.4f} winner={info.get('winner',0)}")

            episode += 1
            
            losses.clear()

            obs, _ = env.reset()
            if cfg.agent.kind in ("rainbow", "rainbow_no_c51"):
                agent.on_episode_reset()
            ep_ret = 0.0
            ep_len = 0

    env.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="cfg.yaml",
        help="Path to config YAML file"
    )
    args, unknown = parser.parse_known_args()

    cfg = OmegaConf.load(args.config)
    cli_cfg = OmegaConf.from_cli(unknown)
    cfg = OmegaConf.merge(cfg, cli_cfg)
    OmegaConf.resolve(cfg)

    device = resolve_device(cfg)
    cfg.device = str(device)

    set_seed(cfg.seed)
    train(cfg)



if __name__ == "__main__":
    main()