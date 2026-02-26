from SAC import SACAgent
import numpy as np
import torch
from tqdm import tqdm
import wandb
import os
from omegaconf import OmegaConf
import time
from collections import deque
import random
from TD7.loadTD7 import TD7
from TD3.load.TD7agent import TD7Wrapper
from utils.model_picker import ModelPicker, OtherGames
from utils.reward_shaping import shape_reward
from RDQN.rainbow_agent import RainbowAgentWrapper

def create_environment(conf):
    if conf.environment == "HockeyEnv":
        import hockey.hockey_env as h_env
        env = h_env.HockeyEnv()
        obs_dim = env.reset()[0].shape[0]
        max_action = float(env.action_space.high[0])
        act_dim = 4
        player1 = SACAgent(conf, obs_dim, act_dim, max_action)
        
        players = {
            "weak": [h_env.BasicOpponent(weak=True), TD7(conf.TD7_path, env), h_env.BasicOpponent(weak=False)], 
            "strong": [RainbowAgentWrapper(conf, obs_dim, conf.RDQN_path),
                       SACAgent(conf, obs_dim, act_dim, max_action).load(conf.SAC_path6, conf.device),
                       SACAgent(conf, obs_dim, act_dim, max_action).load(conf.SAC_path, conf.device),
                       SACAgent(conf, obs_dim, act_dim, max_action).load(conf.SAC_path3, conf.device),
                       SACAgent(conf, obs_dim, act_dim, max_action).load(conf.SAC_path2, conf.device),
                       SACAgent(conf, obs_dim, act_dim, max_action).load(conf.SAC_path4, conf.device),
                       SACAgent(conf, obs_dim, act_dim, max_action).load(conf.SAC_path5, conf.device),
                       SACAgent(conf, obs_dim, act_dim, max_action).load(conf.SAC_reward_shaping, conf.device)
                       ],
            "vstrong": [TD7Wrapper(conf.TD7_path2, env),
                       RainbowAgentWrapper(conf, obs_dim, conf.RDQN_path2),
                       SACAgent(conf, obs_dim, act_dim, max_action).load(conf.SAC_path7, conf.device),
                       SACAgent(conf, obs_dim, act_dim, max_action).load(conf.SAC_path8, conf.device),
                       ]
            }
        model_picker = ModelPicker(players)
        if conf.start_from_checkpoint:
            checkpoint_path = conf.checkpoint_path
            player1.load(checkpoint_path, conf.device)
        # player2 = h_env.BasicOpponent(weak=False)
        actor = (player1, model_picker)
    else:
        import gymnasium as gym
        env = gym.make(conf.environment, render_mode=conf.render_mode)
        obs_dim = env.observation_space.shape[0]
        act_dim = env.action_space.shape[0]
        max_action = float(env.action_space.high[0])
        actor = SACAgent(conf, obs_dim, act_dim, max_action)

    return env, actor

def run_step(conf, env, actor, ob, logging_vars, other_games):        
    if conf.environment == "HockeyEnv":
        env.render(mode=conf.render_mode)
        actor, player2 = actor

        r = random.random()
        if r < conf.other_games_probability and other_games is not None:
            data = other_games.sample()
            if data is not None:
                actor.store_transition(data)
            
        if logging_vars['position'] == 0:
            # goal_player_2 = np.array(env.unwrapped.goal_player_2.position)
            action = actor.act(ob)
            a2 = player2.act(env.obs_agent_two())
            # a2 = np.zeros(4)
            obs, r, d, t, info = env.step(np.hstack([action,a2]))
            obs2 = env.obs_agent_two()
            # r = shape_reward(info,ob,obs,goal_player_2) 
        else:
            # goal_player_1 = np.array(env.unwrapped.goal_player_1.position)
            action = actor.act(ob)
            a2 = player2.act(logging_vars['ob2'])
            # a2 = np.zeros(4)
            obs2, r, d, t, info = env.step(np.hstack([a2, action]))
            info = env.get_info_agent_two()
            r = env.get_reward_agent_two(info)
            obs = env.obs_agent_two()
            logging_vars['ob2'] = obs2
            # r = shape_reward(info,ob,obs,goal_player_1) 
    else:
        action = actor.act(ob)
        obs, r, d, t, info = env.step(action)

    done = d or t
    if info['winner'] == 1:
        logging_vars['won'] += 1
    elif info['winner'] == -1:
        logging_vars['loss'] += 1
        
    actor.store_transition((ob, action, r, obs, done))
    logging_vars['total_reward'] += r
        
    return obs, r, d, t, info, logging_vars       
    
def reset(conf, env, actor, step):
    ob, _info = env.reset()
    if conf.environment == "HockeyEnv":
        position = random.randint(0, 1)
        if position == 1:
            ob2 = ob
            ob = env.obs_agent_two()
        else:
            ob2 = ob # Doesn't matter won't be used
        player1, model_picker = actor
        actor = (player1, model_picker.pick())
        logging_vars = {'total_reward': 0, 'won': 0, 'loss': 0,
                        'position': position,
                        'ob2': ob2}
    else:
        logging_vars = {'total_reward': 0}
    return ob, logging_vars, actor


def log(conf, results, logging_vars, reward_buffer, done=False):
    obs, r, d, t, info = results
    if conf.environment == "HockeyEnv":        
        wandb.log({"Closeness to puck": info['reward_closeness_to_puck'], "Touch puck": info['reward_touch_puck'], "Direction": info['reward_puck_direction']})
        wandb.log({"Wins": logging_vars['won']/logging_vars['max_timesteps'], 
                   "Losses": logging_vars['loss']/logging_vars['max_timesteps']})
    if done:
        episode_reward = logging_vars['total_reward']
        reward_buffer.append(episode_reward)
    
    if len(reward_buffer) == reward_buffer.maxlen:
        wandb.log({"Episode Reward (MA100)": np.mean(reward_buffer)})


def save_checkpoints(conf, actor, i_episode, date_time):
    # Save checkpoints
    if conf.environment == "HockeyEnv":
        actor, _ = actor
    if not os.path.exists(f"./checkpoints/RL_{conf.key}_{date_time}/episode_{i_episode}"):
        os.makedirs(f"./checkpoints/RL_{conf.key}_{date_time}/episode_{i_episode}")
    torch.save(actor.actor.state_dict(), f"./checkpoints/RL_{conf.key}_{date_time}/episode_{i_episode}/actor.pth")
    torch.save(actor.critic.state_dict(), f"./checkpoints/RL_{conf.key}_{date_time}/episode_{i_episode}/critic.pth")

def train_actor(conf, actor):
    if conf.environment == "HockeyEnv":
        actor, _ = actor
    losses = actor.train()
    return losses

def train():
    date_time = time.strftime("%Y-%m-%d-%H-%M-%S")
    np.set_printoptions(suppress=True)

    conf = OmegaConf.load("config.yaml")
    device = torch.device(conf.device)
    
    wandb.init(name=f"hockey_{conf.key}", project='RL_Hockey')

    env, actor_og = create_environment(conf)
    ma_window = 100
    reward_buffer = deque(maxlen=ma_window)
    other_games = OtherGames(conf.other_games_path)
    # other_games = None
    
    losses = []
    max_episodes = conf.max_episodes
    max_timesteps = conf.max_timesteps
    
    x_episode = 2000
    for i_episode in tqdm(range(1, max_episodes+1)):
        if i_episode % x_episode == 0:
            other_games = OtherGames(conf.other_games_path)                            

        ob, logging_vars, actor = reset(conf, env, actor_og, i_episode)
        
        logging_vars['max_timesteps'] = max_timesteps
        for t in range(max_timesteps):
            # if i_episode % 100 == 0:
            x = run_step(conf, env, actor, ob, logging_vars, other_games)
            train_actor(conf, actor)
            if x is not None:
                ob, r, d, t, info, logging_vars = x
                log(conf, (ob, r, d, t, info), logging_vars, reward_buffer, d or t)
            if d or t: break

        model_picker = actor_og[1]
        model_picker.update(actor[1], reward=logging_vars['total_reward'])
        if i_episode % 50 == 0:
            save_checkpoints(conf, actor, i_episode, date_time)
        # if i_episode > 1000:
        #     losses.extend(train_actor(conf, actor))
        

train()

