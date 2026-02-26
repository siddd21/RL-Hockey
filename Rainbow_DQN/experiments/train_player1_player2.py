import csv
import numpy as np
import torch
import random
import argparse

import gymnasium as gym
from pathlib import Path
from hockey import hockey_env as h_env
from utils.action_map import action_map 
from Rainbow_DQN.rainbow_agent import RainbowAgent
from omegaconf import OmegaConf

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def resolve_device(cfg):
    if cfg.device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(cfg.device)

@torch.no_grad()
def evaluate(agent, agent_name,episodes=10,use_weak=False):
    eval_env = h_env.HockeyEnv_BasicOpponent(weak_opponent=use_weak)
    agent.q_eval.eval()
    returns = []
    wins = 0
    for _ in range(episodes):
        obs, _ = eval_env.reset()
        if agent_name=="rainbow":
            agent.on_episode_reset()
        done = False
        ep_ret = 0.0
        while not done:
            a = agent.act(obs, eval_mode=True)
            obs, r, terminated, truncated, info = eval_env.step(action_map[a])
            done = terminated or truncated
            ep_ret += float(r)
        returns.append(ep_ret)
        if info.get("winner", 0) == 1:
            wins += 1
    eval_env.close()
    return float(np.mean(returns)), float(wins / episodes)

def make_env(env_name, use_weak):
    if env_name == 'Hockey':
        env = h_env.HockeyEnv_BasicOpponent(weak_opponent=use_weak)
    else:
        env = gym.make(env_name) 
    return env

def make_env_player2(use_weak):
    env = h_env.HockeyEnv()
    opponent = h_env.BasicOpponent(weak=use_weak)
    return env, opponent

def make_env_player1(use_weak):
    env = h_env.HockeyEnv_BasicOpponent(weak_opponent=use_weak)
    opponent = None
    return env, opponent       

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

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
    
def train(cfg):
    env_name = cfg.env.name
    use_weak_prob = 0.5
    
    use_weak = (np.random.random() < use_weak_prob)
    env = make_env(env_name, use_weak)
    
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
    switch_agent_pers_prob = 0.5  
    
    if not train_csv.exists():
        with open(train_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["step", "episode", "ep_return", "ep_len", "loss", "win_rate", "player", "opponent_type"])
    if not eval_csv.exists():
        with open(eval_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["step", "eval_return_mean", "eval_win_rate"])

    
    train_as_player_2 = (rng.random() < switch_agent_pers_prob)
    use_weak = (rng.random() < use_weak_prob)
    
    if train_as_player_2:
        env, opponent = make_env_player2(use_weak)
        _, _ = env.reset(seed=cfg.seed)
        obs = env.obs_agent_two()
    else:
        env, opponent = make_env_player1(use_weak)
        obs, _ = env.reset(seed=cfg.seed)
    if cfg.agent.kind=="rainbow":
        agent.on_episode_reset()
    step = 0
    episode = 0
    ep_ret = 0.0
    ep_len = 0
    losses = []
    wins = 0
    train_win_rate = 0

    print(f"Device: {agent.device}, obs_dim={obs_dim}, n_actions={n_actions}")
    print(f"Starting with {'WEAK' if use_weak else 'STRONG'} opponent as {'PLAYER_2' if train_as_player_2 else 'PLAYER_1'}")

    while step < total_steps:
        a = agent.act(obs, eval_mode=False)
        
        if train_as_player_2:
            opponent_obs = env._get_obs()
            opp_action = opponent.act(opponent_obs)
            joint_action = np.hstack([opp_action, action_map[a]])
            _, _, terminated, truncated, info = env.step(joint_action)
            obs2 = env.obs_agent_two()
            info2 = env.get_info_agent_two()
            r = env.get_reward_agent_two(info2)
        else:
            obs2, r, terminated, truncated, info = env.step(action_map[a])
        
        done = terminated or truncated
        
        if train_as_player_2:
            if info.get('winner', 0) == -1: 
                wins += 1
        else:
            if info.get('winner', 0) == 1: 
                wins += 1
        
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
            mean_ret, win_rate = evaluate(agent, episodes=10, agent_name=cfg.agent.kind,use_weak=use_weak)
            with open(eval_csv, "a", newline="") as f:
                csv.writer(f).writerow([step, mean_ret, win_rate])
            print(f"[EVAL] step={step}  mean_return={mean_ret:.3f}  win_rate={win_rate:.3f}")

        if step % save_interval_steps == 0:
            path = agent.save(str(ckpt_dir), step)
            print(f"[CKPT] saved {path}")

        if done:
            avg_loss = float(np.mean(losses)) if losses else 0.0
            if episode > 0:
                train_win_rate = wins / episode
            
            player_str = "PLAYER_2" if train_as_player_2 else "PLAYER_1"
            opponent_str = "WEAK" if use_weak else "STRONG"
            
            with open(train_csv, "a", newline="") as f:
                csv.writer(f).writerow([step, episode, ep_ret, ep_len, avg_loss, train_win_rate, player_str, opponent_str])

            print(f"ep={episode} step={step} ret={ep_ret:.2f} len={ep_len} avg_loss={avg_loss:.4f} [{player_str}/{opponent_str}] win_rate={train_win_rate:.4f}")

            episode += 1
            losses.clear()
            
            train_as_player_2 = (rng.random() < switch_agent_pers_prob)
            use_weak = (rng.random() < use_weak_prob)
            env.close()
            
            if train_as_player_2:
                env, opponent = make_env_player2(use_weak)
                _, _ = env.reset()
                obs = env.obs_agent_two()
            else:
                env, opponent = make_env_player1(use_weak)
                obs, _ = env.reset()

            if cfg.agent.kind=="rainbow":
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