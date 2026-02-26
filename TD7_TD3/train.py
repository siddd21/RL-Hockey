import os
import random
import numpy as np
import torch
import hockey.hockey_env as h_env
import csv
import time
import importlib

_reward_shaper = None
try:
    _reward_shaper = importlib.import_module("reward_shaper")
except ImportError:
    _reward_shaper = None

shape_reward = getattr(_reward_shaper, "shape_reward", None)

def _append_row(path, fieldnames, row):
    exists = os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            w.writeheader()
        w.writerow(row)

def train(
    agent,
    total_steps: int,
    eval_interval: int,
    save_dir: str,
    seed: int,
    switch_agent_pers: bool,
    reward_shaping: bool,
    max_episode_steps: int = 1000,
    weak_prob: float = 0.5,
    run_name: str = "basic_mix",
):
    os.makedirs(save_dir, exist_ok=True)

    if reward_shaping and shape_reward is None:
        raise ImportError(
            "reward_shaping=True but reward_shaper.py is not available. "
            "Set reward_shaping=False or add reward_shaper.py."
        )

    agent_name = str(agent.__class__.__name__.lower())
    noise_type = str(agent.noise_type)

    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    episodes_csv = os.path.join(
    save_dir,
    f"{agent_name}_{noise_type}_{run_name}_episodes.csv"
)

    losses_csv = os.path.join(
        save_dir,
        f"{agent_name}_{noise_type}_{run_name}_losses.csv"
    )
    if reward_shaping:
        ep_fields = ["timestamp", "seed", "episode", "end_step", "opponent", "player", "ep_return", "shaped_return", "ep_len"]
    else:
        ep_fields = ["timestamp", "seed", "episode", "end_step", "opponent", "player", "ep_return", "ep_len"]
    loss_fields_td3 = ["timestamp", "seed", "step", "critic1_loss", "critic2_loss", "actor_loss"]
    loss_fields_td7 = ["timestamp", "seed", "step", "encoder_loss", "critic_loss", "actor_loss"]

    def make_env_player2(weak: bool):
        env = h_env.HockeyEnv()
        return env, h_env.BasicOpponent(weak=weak, keep_mode=True)

    def make_env_player1(weak: bool):
        return h_env.HockeyEnv_BasicOpponent(weak_opponent=weak), None

    if switch_agent_pers:
        train_as_player2 = (rng.random() < 0.5)
    else:
        train_as_player2 = False

    use_weak = (rng.random() < weak_prob)
    if train_as_player2:
        env, opponent = make_env_player2(use_weak)
        base_obs, _ = env.reset(seed=seed)
        obs = env.obs_agent_two()
    else:
        env, opponent = make_env_player1(use_weak)
        obs, _ = env.reset(seed=seed)

    if agent.noise_type == "pink" or agent.noise_type == "brown":
        agent.action_noise.reset()
    else:
        pass

    ep_return, ep_len = 0, 0
    original_ep_return = 0.0
    episode = 0

    for step in range(1, total_steps + 1):
        # action
        if step < agent.warmup:
            if train_as_player2:
                action = env.action_space.sample()[:4]
            else:
                action = env.action_space.sample()
        else:
            action = agent.choose_action(obs, evaluate=False)

        if train_as_player2:
            opponent_obs = env._get_obs()
            opponent_action = opponent.act(opponent_obs)
            env_action = np.hstack([opponent_action, action])

            opponent_next_obs, _, terminated, truncated, info = env.step(env_action)

            next_obs = env.obs_agent_two()
            info_two = env.get_info_agent_two()
            reward = env.get_reward_agent_two(info_two)
        else:
            next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        original_reward = reward
        if reward_shaping:
            if train_as_player2:
                state_for_shape = opponent_obs.copy()
                next_state_for_shape = opponent_next_obs.copy()
                state_for_shape[0:2] = opponent_obs[6:8]
                next_state_for_shape[0:2] = opponent_next_obs[6:8]
                reward = shape_reward(
                    info_two,
                    state_for_shape,
                    next_state_for_shape,
                    env.unwrapped.goal_player_1.position,
                )
            else:
                reward = shape_reward(
                    info,
                    obs,
                    next_obs,
                    env.unwrapped.goal_player_2.position,
                )
        agent.remember(obs, action, float(reward), next_obs, done)

        losses = None
        if step >= agent.warmup:
            losses = agent.learn()  # expects dict or None

        # log losses (raw) if present
        if "td3" in agent_name:
            loss_fields = loss_fields_td3
            if isinstance(losses, dict):
                _append_row(losses_csv, loss_fields, {
                    "timestamp": int(time.time()),
                    "seed": seed,
                    "step": step,
                    "critic1_loss": losses.get("critic1_loss", ""),
                    "critic2_loss": losses.get("critic2_loss", ""),
                    "actor_loss": losses.get("actor_loss", ""),
                })
        elif "td7" in agent_name:
            loss_fields = loss_fields_td7
            if isinstance(losses, dict):
                _append_row(losses_csv, loss_fields, {
                    "timestamp": int(time.time()),
                    "seed": seed,
                    "step": step,
                    "encoder_loss": losses.get("encoder_loss", ""),
                    "critic_loss": losses.get("critic_loss", ""),
                    "actor_loss": losses.get("actor_loss", ""),
                })

        obs = next_obs
        ep_return += float(reward)
        if reward_shaping:
            original_ep_return += float(original_reward)
        ep_len += 1

        # checkpoint
        if eval_interval > 0 and step % eval_interval == 0:
            new_dir = f"{save_dir}_{episode}"
            os.makedirs(new_dir, exist_ok=True)
            agent.save_models(new_dir)
            print(f"[SAVE] step={step} saved to {new_dir}")

        # episode end
        if done or ep_len >= max_episode_steps:
            episode += 1
            tag = "WEAK" if use_weak else "STRONG"
            player_tag = "PLAYER2" if train_as_player2 else "PLAYER1"
            if reward_shaping:
                print(
                    f"step={step} | ep={episode} | {player_tag} | BASIC-{tag} "
                    f"return={ep_return:.2f} original={original_ep_return:.2f} len={ep_len}"
                )
            else:
                print(f"step={step} | ep={episode} | {player_tag} | BASIC-{tag} return={ep_return:.2f} len={ep_len}")

            if reward_shaping:
                _append_row(episodes_csv, ep_fields, {
                    "timestamp": int(time.time()),
                    "seed": seed,
                    "episode": episode,
                    "end_step": step,
                    "opponent": tag,
                    "player": player_tag,
                    "ep_return": float(original_ep_return),
                    "shaped_return": float(ep_return),
                    "ep_len": int(ep_len),
                })
            else:
                _append_row(episodes_csv, ep_fields, {
                    "timestamp": int(time.time()),
                    "seed": seed,
                    "episode": episode,
                    "end_step": step,
                    "opponent": tag,
                    "player": player_tag,
                    "ep_return": float(ep_return),
                    "ep_len": int(ep_len),
                })

            env.close()
            ep_return, ep_len = 0.0, 0
            original_ep_return = 0.0
            if switch_agent_pers:
                train_as_player2 = (rng.random() < 0.5)
            else:
                train_as_player2 = False
            use_weak = (rng.random() < weak_prob)
            if train_as_player2:
                env, opponent = make_env_player2(use_weak)
                base_obs, _ = env.reset()
                obs = env.obs_agent_two()
            else:
                env, opponent = make_env_player1(use_weak)
                obs, _ = env.reset()

    env.close()
    os.makedirs(f"{save_dir}_final", exist_ok=True)
    agent.save_models(f"{save_dir}_final")
    print(f"[DONE] finished. saved to {save_dir}")
    print(f"[LOGS] {episodes_csv}")
    print(f"[LOGS] {losses_csv}")

