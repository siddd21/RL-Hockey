import os
import csv
import time
import numpy as np
import torch
import random
import argparse
import gymnasium as gym
from pathlib import Path
from hockey import hockey_env as h_env
from utils.action_map import action_map 
from omegaconf import OmegaConf
from Rainbow_DQN.rainbow_agent import RainbowAgent

#Variables from environment
SCALE = 60.0 
VIEWPORT_W = 600
VIEWPORT_H = 480
W = VIEWPORT_W / SCALE
H = VIEWPORT_H / SCALE
CENTER_X = W / 2
CENTER_Y = H / 2


def resolve_device(cfg):
    if cfg.device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(cfg.device)

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

@torch.no_grad()
def evaluate(env, agent: RainbowAgent, episodes: int = 10):
    agent.q_eval.eval()
    returns = []
    wins = 0
    for _ in range(episodes):
        obs, _ = env.reset()
        agent.on_episode_reset()
        done = False
        ep_ret = 0.0
        while not done:
            a = agent.act(obs, eval_mode=True)
            obs, r, terminated, truncated, info = env.step(action_map[a])
            done = terminated or truncated
            ep_ret += float(r)
        returns.append(ep_ret)
        if info.get("winner", 0) == 1:
            wins += 1
    return float(np.mean(returns)), float(wins / episodes)

def make_env(env_name,use_weak):
    if env_name=='Hockey':
        env = h_env.HockeyEnv_BasicOpponent(weak_opponent=use_weak)
    else:
        env=gym.make(env_name) 
    return env       

def potential_reward(p1_pos, puck_pos, goal_player_2, w_puck=1, w_goal=1):
    p1_pos=np.asarray(p1_pos,dtype=np.float32)+np.array([CENTER_X,CENTER_Y],dtype=np.float32)
    puck_pos=np.asarray(puck_pos,dtype=np.float32)+np.array([CENTER_X,CENTER_Y],dtype=np.float32)
    goal_player_2=np.asanyarray(goal_player_2,dtype=np.float32)
    
    dist_p1_puck = np.linalg.norm(p1_pos - puck_pos)
    dist_puck_goal = np.linalg.norm(goal_player_2- puck_pos)

    # negative distances => closer => higher potential
    return float(-w_puck*dist_p1_puck - w_goal*dist_puck_goal)

def shape_reward(info,state,next_state,goal_player_2,gamma=0.99,clip=True):
    r_env=0
    winner=info.get("winner", 0)
    if winner == 1:
        r_env += 10.0
    elif winner == -1:
        r_env -= 10.0
    
    p1_pos_st=state[0:2]
    puck_pos_st=state[12:14]   
    p1_pos_nxt_st=next_state[0:2] 
    puck_pos_nxt_st=next_state[12:14]

    r_st=potential_reward(p1_pos_st,puck_pos_st,goal_player_2, w_puck=0.5,w_goal=1)
    r_nxt_st=potential_reward(p1_pos_nxt_st,puck_pos_nxt_st,goal_player_2,w_puck=0.5,w_goal=1)

    r = r_env + (gamma * r_nxt_st - r_st)
    #print(gamma * r_nxt_st - r_st)
    if clip:
        r = float(np.clip(r, -10.0, 10.0))
    return float(r)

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
    use_shaped_reward=cfg.use_shaped_reward
    goal_player_2=np.array(env.unwrapped.goal_player_2.position)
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

    if not train_csv.exists():
        with open(train_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["step", "episode", "ep_return", "ep_len", "loss", "win_rate","env_reward"])
    if not eval_csv.exists():
        with open(eval_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["step", "eval_return_mean", "eval_win_rate"])


    step = 0
    episode = 0

    obs, _ = env.reset()
    agent.on_episode_reset()
    ep_ret = 0.0
    env_ret=0.0
    ep_len = 0
    losses = []
    wins=0
    train_win_rate=0

    print(f"Device: {agent.device}, obs_dim={obs_dim}, n_actions={n_actions}")
    print(f"Starting with {'WEAK' if use_weak else 'STRONG'} opponent")

    while step < total_steps:
        a = agent.act(obs, eval_mode=False)
        obs2, r, terminated, truncated, info = env.step(action_map[a])
        
        done = terminated or truncated
        if info['winner']==1:
            wins+=1
        env_ret+=float(r)
        if use_shaped_reward:
            pt_r=shape_reward(info,obs,obs2,goal_player_2)    
            agent.store_step(obs, a, pt_r, obs2, done)
            ep_ret += float(pt_r)
        else:
            agent.store_step(obs, a, r, obs2, done) 
            ep_ret += float(r) 

        obs = obs2
        ep_len += 1
        step += 1

        loss = None
        if step >= learn_starts:
            loss = agent.learn()
            if loss is not None:
                losses.append(loss)

        if step % eval_interval_steps == 0:
            mean_ret, win_rate = evaluate(env, agent, episodes=10)
            with open(eval_csv, "a", newline="") as f:
                csv.writer(f).writerow([step, mean_ret, win_rate])
            print(f"[EVAL] step={step}  mean_return={mean_ret:.3f}  win_rate={win_rate:.3f}")

        if step % save_interval_steps == 0:
            path = agent.save(str(ckpt_dir), step)
            print(f"[CKPT] saved {path}")

        if done:
            avg_loss = float(np.mean(losses)) if losses else 0.0
            if episode>0:
                train_win_rate=wins/episode
            with open(train_csv, "a", newline="") as f:
                csv.writer(f).writerow([step, episode, ep_ret, ep_len, avg_loss, train_win_rate,env_ret])

            print(f"ep={episode} step={step} ret={ep_ret:.2f} len={ep_len} avg_loss={avg_loss:.4f} winner={info.get('winner',0)} win_rate={train_win_rate:.4f} env_ret={env_ret:.4f} ")

            episode += 1
            losses.clear()
            
            use_weak = (rng.random() < use_weak_prob)
            env.close()
            env = make_env(env_name, use_weak)
            obs, _ = env.reset()
            agent.on_episode_reset()
            ep_ret = 0.0
            env_ret = 0.0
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