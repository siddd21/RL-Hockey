import time
import numpy as np
import torch
import hockey.hockey_env as h_env


def watch(
    agent,
    agent_ckpt: str,
    opponent_type: str,
    opponent=None,
    opponent_ckpt: str | None = None,
    episodes: int = 5,
    fps: int = 60,
    seed: int = 0,
):
    agent_name = agent.__class__.__name__.lower()

    if opponent_type == "basic_weak":
        env = h_env.HockeyEnv_BasicOpponent(weak_opponent=True)
    elif opponent_type == "basic_strong":
        env = h_env.HockeyEnv_BasicOpponent(weak_opponent=False)
    elif opponent_type == "selfplay":
        env = h_env.HockeyEnv()
        if opponent is None or opponent_ckpt is None:
            raise ValueError("For opponent_type='selfplay' you must pass opponent and opponent_ckpt.")

    # load agent
    if hasattr(agent, "load_models"):
        agent.load_models(agent_ckpt)
    else:
        agent.actor.load_state_dict(torch.load(agent_ckpt, map_location=agent.device))

    agent.actor.eval()
    if "td7" in agent_name and hasattr(agent, "fixed_encoder"):
        agent.fixed_encoder.eval()

    # load opponent
    if opponent_type == "selfplay":
        opp_name = opponent.__class__.__name__.lower()
        if hasattr(opponent, "load_models"):
            opponent.load_models(opponent_ckpt)
        else:
            opponent.actor.load_state_dict(torch.load(opponent_ckpt, map_location=opponent.device))

        opponent.actor.eval()
        if "td7" in opp_name and hasattr(opponent, "fixed_encoder"):
            opponent.fixed_encoder.eval()

    for ep in range(episodes):
        obs1, _ = env.reset(seed=seed + ep)
        obs2 = env.obs_agent_two() if opponent_type == "selfplay" else None

        done = False
        ep_return = 0.0

        while not done:
            env.render()

            a1 = agent.choose_action(obs1, evaluate=True)

            if opponent_type == "selfplay":
                a2 = opponent.choose_action(obs2, evaluate=True)
                action = np.concatenate([a1, a2], axis=0)
            else:
                action = a1

            next_obs1, reward1, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            if opponent_type == "selfplay":
                obs2 = env.obs_agent_two()

            obs1 = next_obs1
            ep_return += float(reward1)
            time.sleep(1.0 / fps)

        tag = "SELFPLAY" if opponent_type == "selfplay" else opponent_type.upper()
        print(f"[RENDER {tag}] Episode {ep + 1} return (agent): {ep_return:.2f}")

    env.close()