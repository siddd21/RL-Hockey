import argparse
import os
import time
import copy
import random
from pathlib import Path
import yaml

import hockey.hockey_env as h_env
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import torch

from TD3agent import TD3Agent
from TD7agent import TD7Agent
from train import train
from watch import watch

def load_agent_cfg(path) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)
    
def build_agent(env, args, name):
    if args.agent == "td7":
        cfg = load_agent_cfg("./configs/td7.yaml")
        hp = cfg[args.agent]
        sp = cfg.get("selfplay", {})
        agent = TD7Agent(
            state_shape=env.observation_space.shape,
            action_shape=(4,),
            env=env,
            max_episode_steps=1000,
            per=args.per,
            hp=hp,
            noise_type=args.noise_type
        )
    elif args.agent == "td3":
        cfg = load_agent_cfg("./configs/td3.yaml")
        hp = cfg[args.agent]
        sp = cfg.get("selfplay", {})
        agent = TD3Agent(
            state_shape=env.observation_space.shape,
            action_shape=(4,),
            env=env,
            max_episode_steps=1000,
            hp=hp,
            noise_type=args.noise_type
        )
    return agent

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", type=str, required=True, choices=["td3", "td7"])
    parser.add_argument("--selfplay", action="store_true", help="Use self-play for Hockey (TD7 only)")
    parser.add_argument("--noise_type", type=str, default="white", choices=["white", "pink", "brown"])
    parser.add_argument("--per", type=bool, default=True, help="Priority experience replay flag for TD7")
    parser.add_argument("--opponent", type=str, default="basic_strong", choices=["basic_strong", "basic_weak", "td3", "td7"])
    parser.add_argument("--opponent_ckpt", type=str, default=None)
    parser.add_argument("--switch_perspective", type=bool, default=False, help="Swicth agent's player perspective when training")
    parser.add_argument("--reward_shaping", type=bool, default=False, help="Use custom reward shaper for training")
    parser.add_argument("--render_episodes", type=int, default=5)
    parser.add_argument("--total_steps", type=int, default=100_000)
    parser.add_argument("--eval_interval", type=int, default=10_000)
    parser.add_argument("--mode", type=str, required=True, choices=["train", "eval", "render"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save_dir", type=str, default="test")
    parser.add_argument("--load_dir", type=str, default="", help="Agent policy for rendering or selfplay")
    parser.add_argument("--run_name", type=str, default=None, help="Run name (required when mode is train)")

    args = parser.parse_args()

    # Validate that --run_name is provided when mode is train
    if args.mode == "train" and args.run_name is None:
        parser.error("--run_name is required when --mode is 'train'")

    env = h_env.HockeyEnv()
    env_basic = h_env.HockeyEnv_BasicOpponent(weak_opponent=False)

    agent = build_agent(env, args, args.agent)
    if args.mode == "train":
        train(
            agent, 
            total_steps=args.total_steps,
            eval_interval=args.eval_interval,
            save_dir=args.save_dir,
            seed=args.seed,
            switch_agent_pers=args.switch_perspective,
            reward_shaping=args.reward_shaping,
            max_episode_steps=1000,
            weak_prob=0.5,
            run_name=args.run_name,
        )
    elif args.mode == "render":
        if "basic" in args.opponent:
            watch(
                agent=agent,
                agent_ckpt=args.load_dir,
                opponent_type=args.opponent,
                opponent=None,
                opponent_ckpt=None,
                episodes=args.render_episodes,
                fps=60,
                seed=args.seed
            )
        else:
            opponent = build_agent(env, args, name=args.opponent)
            watch(
                agent=agent,
                agent_ckpt=args.load_dir,
                opponent_type="selfplay",
                opponent=opponent,
                opponent_ckpt=args.opponent_ckpt,
                episodes=args.render_episodes,
                fps=60,
                seed=args.seed
            )

if __name__ == "__main__":
    main()
