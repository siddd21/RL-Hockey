import csv
import numpy as np
import torch
import random
import argparse

from pathlib import Path
from hockey import hockey_env as h_env
from utils.action_map import action_map
from Rainbow_DQN.rainbow_agent import RainbowAgent
from omegaconf import OmegaConf

from experiments.selfplay import build_opponents, pick_opponent,evaluate_all_opponents,load_rainbow_opponent,update_adaptive_probs

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def resolve_device(cfg):
    if cfg.device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(cfg.device)

def make_agent(cfg, device, n_actions):
    kind = cfg.agent.kind
    obs_dim = cfg.env.obs_dim
    if kind == "rainbow":
        a_cfg = cfg.agent.rainbow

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

        if cfg.resume.enabled:
            agent.load(cfg.resume.player_ckpt)
        return agent
    

def log_training_stats(step, phase, opponents, stats, opponent_probs, train_stats_csv):
    rows = []
    for name in opponents.keys():
        ep = int(stats[name]["episodes"])
        w = int(stats[name]["wins"])
        l = int(stats[name]["losses"])
        t = int(stats[name]["ties"])
        wr = (w / ep) if ep > 0 else np.nan
        lr = (l / ep) if ep > 0 else np.nan
        is_snap = int(name.startswith("SelfSnap_"))
        sp = float(opponent_probs.get(name, 0.0)) if opponent_probs is not None else np.nan
        rows.append([step, phase, name, is_snap, ep, w, l, t, wr, lr, sp])

    with open(train_stats_csv, "a", newline="") as f:
        csv.writer(f).writerows(rows)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_config(path: str):
    cfg = OmegaConf.load(path)
    cli_cfg = OmegaConf.from_cli()
    cfg = OmegaConf.merge(cfg, cli_cfg)
    OmegaConf.resolve(cfg)
    return cfg        

def train(cfg):
    rng = np.random.default_rng(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    obs_dim = 18
    n_actions = len(action_map)
   

    agent = make_agent(cfg, device, n_actions)

    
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
    next_eval_step = eval_interval_steps
    do_eval_now = False
   

    opponents = build_opponents(obs_dim, n_actions, device)
    stats = {name: {"episodes": 0, "wins": 0, "losses": 0, "ties": 0} for name in opponents.keys()}

    # curriculum params
    phase = 0
    weak_target, strong_target, expert_target = 0.70, 0.65, 0.50
    sustain = 2
    weak_pass = strong_pass = expert_pass = 0

    snapshot_iter, max_snapshots = 0, 4
    snapshot_names = []

    opponent_probs = {name: 0.0 for name in opponents.keys()}
    opponent_probs["BasicWeak"] = 1.0


    if not train_csv.exists():
        with open(train_csv, "w", newline="") as f:
            csv.writer(f).writerow(["step", "episode", "phase", "opponent", "ep_return", "ep_len", "winner", "avg_loss"])

    train_stats_csv = out_dir / "train_curriculum_v3_stats.csv"
    if not train_stats_csv.exists():
        with open(train_stats_csv, "w", newline="") as f:
            csv.writer(f).writerow([
                "step", "phase",
                "opponent_name", "is_snapshot",
                "train_episodes", "train_wins", "train_losses", "train_ties",
                "train_win_rate", "train_loss_rate",
                "sample_prob" 
            ])        

    if not eval_csv.exists():
        with open(eval_csv, "w", newline="") as f:
            csv.writer(f).writerow([
                "step", "phase",
                "opponent_name", "opponent_type",
                "is_snapshot",
                "eval_return_mean", "eval_win_rate",
                "episodes_eval"
            ])

    
    current_name = pick_opponent(opponent_probs, rng)
    current_cfg = opponents[current_name]
    current_type = current_cfg["type"]

    if current_type == "basic":
        env = h_env.HockeyEnv_BasicOpponent(weak_opponent=current_cfg["weak"])
    else:
        env = h_env.HockeyEnv()
    

    obs, _ = env.reset(seed=cfg.seed)
    if cfg.agent.kind=="rainbow":
     agent.on_episode_reset()
    if current_type != "basic" and current_cfg.get("agent") is not None and hasattr(current_cfg["agent"], "on_episode_reset"):
        current_cfg["agent"].on_episode_reset()

    step = 0
    episode = 0
    ep_ret = 0.0
    ep_len = 0
    losses = []
    train_wins = 0
    print(f"Device={device}, obs_dim={obs_dim}, n_actions={n_actions}")
    print(f"Starting curriculum. Initial opponent={current_name} (type={current_type})")
    print(f"Opponents: {list(opponents.keys())}")

    while step < total_steps:
        a1_idx = agent.act(obs, eval_mode=False)
        a1 = np.asarray(action_map[a1_idx], dtype=np.float32)

        if current_type == "basic":
            obs_next, r, terminated, truncated, info = env.step(a1)
        else:
            obs2 = env.obs_agent_two()
            opp = current_cfg["agent"]

            if current_type == "discrete":
                a2_idx = opp.act(obs2)
                a2 = np.asarray(action_map[a2_idx], dtype=np.float32)
            else:  
                if "TD3" in current_name or "TD7" in current_name:
                        a2 = opp.choose_action(obs2)
                else:        
                    a2 = opp.act(obs2)
                a2 = np.asarray(a2, dtype=np.float32)        

            joint = np.hstack([a1, a2]).astype(np.float32)
            obs_next, r, terminated, truncated, info = env.step(joint)

        done = terminated or truncated
        agent.store_step(obs, a1_idx, r, obs_next, done)

        obs = obs_next
        ep_ret += float(r)
        ep_len += 1
        step += 1

        if step >= learn_starts:
            loss = agent.learn()
            if loss is not None:
                losses.append(loss)

        if step % save_interval_steps == 0:
            ckpt_path = agent.save(str(ckpt_dir), step)
            print(f"[CKPT] step={step} saved={ckpt_path}")

        
        if step >= next_eval_step:
            do_eval_now = True
            while next_eval_step <= step:
                next_eval_step += eval_interval_steps
        if done:
            winner = int(info.get("winner", 0))

            stats[current_name]["episodes"] += 1
            if winner == 1:
                stats[current_name]["wins"] += 1
            elif winner == -1:
                stats[current_name]["losses"] += 1
            else:
                stats[current_name]["ties"] += 1

            if winner == 1:
                train_wins += 1

            train_win_rate = train_wins / max(1, episode + 1)
 
            avg_loss = float(np.mean(losses)) if losses else 0.0
            with open(train_csv, "a", newline="") as f:
                csv.writer(f).writerow([step, episode, phase, current_name, ep_ret, ep_len, winner, avg_loss])
            
            print(f"ep={episode} step={step} opponent={current_name} ret={ep_ret:.2f} len={ep_len} train_wr={train_win_rate:.3f}")

            if do_eval_now:
                eval_results = evaluate_all_opponents(
                    agent=agent,
                    opponents=opponents,
                    phase=phase,
                    step=step,
                    episodes=20,
                    eval_csv=eval_csv,
                )

                def wr(name):
                    return eval_results.get(name, {}).get("wr", np.nan)

                weak_wr = wr("BasicWeak")
                strong_wr = wr("BasicStrong")

                print(f"[EVAL] step={step} phase={phase} weak={weak_wr:.3f} strong={strong_wr:.3f}")

                log_training_stats(step, phase, opponents, stats, opponent_probs, train_stats_csv)

                do_eval_now = False

                # phase transitions
                if phase == 0:
                    ok = (not np.isnan(weak_wr)) and (weak_wr >= weak_target)
                    weak_pass = (weak_pass + 1) if ok else 0
                    if weak_pass >= sustain:
                        phase = 1
                        strong_pass = 0
                        print("[CURRICULUM] Phase 0 -> 1 (0.8 strong / 0.2 weak)")

                elif phase == 1:
                    ok = (not np.isnan(strong_wr)) and (strong_wr >= strong_target)
                    strong_pass = (strong_pass + 1) if ok else 0
                    if strong_pass >= sustain:
                        phase = 2
                        expert_pass = 0
                        print("[CURRICULUM] Phase 1 -> 2 (experts adaptive + floors)")

                else:

                    expert_names = [n for n in opponents.keys() if "Expert" in n]
                    


                    all_ok = True
                    for n in expert_names:
                        n_wr = eval_results.get(n, {}).get("wr", np.nan)
                        if np.isnan(n_wr) or n_wr < expert_target:
                            all_ok = False
                            break

                    expert_pass = (expert_pass + 1) if all_ok else 0

                    if expert_pass >= sustain and snapshot_iter < max_snapshots:
                        snap_dir = ckpt_dir / "self_snapshots"
                        ensure_dir(snap_dir)

                    
                        snap_path = agent.save(str(snap_dir), step)
                        snap_name = f"SelfSnap_{snapshot_iter}"

                        opponents[snap_name] = {
                            "type": "discrete",
                            "agent": load_rainbow_opponent(snap_path, obs_dim, n_actions, device),
                        }
                        stats[snap_name] = {"episodes": 0, "wins": 0, "losses": 0, "ties": 0}
                        opponent_probs[snap_name] = 0.0
                        snapshot_names.append(snap_name)

                        snapshot_iter += 1
                        expert_pass = 0
                        print(f"[CURRICULUM] Added snapshot opponent: {snap_name} ({snap_path})")

                # update opponent probs
                opponent_probs = {k: opponent_probs.get(k, 0.0) for k in opponents.keys()}

                if phase == 0:
                    for k in opponent_probs: opponent_probs[k] = 0.0
                    opponent_probs["BasicWeak"] = 1.0

                elif phase == 1:
                    for k in opponent_probs: opponent_probs[k] = 0.0
                    opponent_probs["BasicStrong"] = 0.8
                    opponent_probs["BasicWeak"] = 0.2

                else:
                    floors = {"BasicWeak": 0.05, "BasicStrong": 0.10}
                    expert_names = [n for n in opponents.keys() if "Expert" in n]
                    adaptive = expert_names + snapshot_names
                    update_adaptive_probs(opponent_probs, stats, floors, adaptive, alpha=0.7)

                expert_names = sorted([n for n in opponents.keys() if "Expert" in n])

                print(f"[EVAL] step={step} phase={phase} weak={weak_wr:.3f} strong={strong_wr:.3f}")
                print("[EVAL] Experts:")
                for n in expert_names:
                    n_wr = eval_results.get(n, {}).get("wr", np.nan)
                    n_ret = eval_results.get(n, {}).get("ret", np.nan)
                    print(f"  - {n:<20} wr={n_wr:.3f}  ret={n_ret:.2f}")

            # sample next opponent
            current_name = pick_opponent(opponent_probs, rng)
            current_cfg = opponents[current_name]
            current_type = current_cfg["type"]

            env.close()
            if current_type == "basic":
                env = h_env.HockeyEnv_BasicOpponent(weak_opponent=current_cfg["weak"])
                
            else:
                env = h_env.HockeyEnv()
                

            obs, _ = env.reset()
            if cfg.agent.kind=="rainbow":
                agent.on_episode_reset()
            if current_type != "basic" and current_cfg.get("agent") is not None and hasattr(current_cfg["agent"], "on_episode_reset"):
                current_cfg["agent"].on_episode_reset()

            ep_ret = 0.0
            ep_len = 0
            losses.clear()
            episode += 1
            

    env.close()
    print("Training finished.")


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