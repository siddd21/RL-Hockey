import random
import glob
import os
import pickle
import numpy as np

import random

class ModelPicker:
    def __init__(self, pools):
        self.pools = pools
        self.rng = random.Random()

        self.available_buckets = [b for b in ["weak", "strong", "vstrong"]
                                  if b in pools and len(pools[b]) > 0]

        self.min_bucket_probs = {"weak": 0.15, "strong": 0.10, "vstrong": 0.0}
        self.explore = 0.15
        self.ema_beta = 0.05
        self.alpha_bucket = 2.0
        self.alpha_model = 2.5

        self.stats = {}
        for b in self.available_buckets:
            for m in self.pools[b]:
                self.stats[m] = {"n": 0, "ema_loss": 0.5}  # unknown => 0.5

        self.total_updates = 0

    def normalize(self, weights):
        s = sum(max(0.0, v) for v in weights.values())
        if s <= 0:
            n = len(weights)
            return {k: 1.0 / n for k in weights}
        return {k: max(0.0, v) / s for k, v in weights.items()}

    def mix_with_uniform(self, probs, keys, explore):
        n = len(keys)
        uni = 1.0 / n
        out = {}
        for k in keys:
            out[k] = (1.0 - explore) * probs.get(k, 0.0) + explore * uni
        return self.normalize(out)

    def apply_min_bucket_probs(self, adaptive_bucket_probs):
        mins = {b: (self.min_bucket_probs.get(b, 0.0) if b in self.available_buckets else 0.0)
                for b in self.available_buckets}
        min_sum = sum(mins.values())

        remaining = 1.0 - min_sum
        adaptive = self.normalize({b: adaptive_bucket_probs.get(b, 0.0) for b in self.available_buckets})

        out = {b: mins[b] + remaining * adaptive[b] for b in self.available_buckets}
        return self.normalize(out)

    def sample_from_probs(self, probs, ordered_keys):
        r = self.rng.random()
        cum = 0.0
        for k in ordered_keys:
            cum += probs.get(k, 0.0)
            if r <= cum:
                return k
        return ordered_keys[-1]

    def update(self, model, *, did_win=None, reward=None):
        if model not in self.stats:
            self.stats[model] = {"n": 0, "ema_loss": 0.5}

        if did_win is None:
            did_win = (reward > 0)

        loss = 0.0 if did_win else 1.0

        st = self.stats[model]
        if st["n"] == 0:
            st["ema_loss"] = loss
        else:
            b = self.ema_beta
            st["ema_loss"] = (1.0 - b) * st["ema_loss"] + b * loss

        st["n"] += 1
        self.total_updates += 1

    def pick(self):
        if self.total_updates == 0:
            bucket_probs = {b: 1.0 / len(self.available_buckets) for b in self.available_buckets}
        else:
            bucket_scores = {}
            for b in self.available_buckets:
                ms = self.pools[b]
                bucket_scores[b] = sum(self.stats[m]["ema_loss"] for m in ms) / max(1, len(ms))

            adaptive_bucket = {b: (bucket_scores[b] ** self.alpha_bucket) for b in self.available_buckets}
            adaptive_bucket = self.normalize(adaptive_bucket)

            bucket_probs = self.apply_min_bucket_probs(adaptive_bucket)

            bucket_probs = self.mix_with_uniform(bucket_probs, self.available_buckets, self.explore)

        bucket = self.sample_from_probs(bucket_probs, ["weak", "strong", "vstrong"] if len(self.available_buckets) == 3 else self.available_buckets)

        models = self.pools[bucket]
        if self.total_updates == 0:
            model_probs = {m: 1.0 / len(models) for m in models}
        else:
            raw = {m: (self.stats[m]["ema_loss"] ** self.alpha_model) for m in models}
            model_probs = self.normalize(raw)
            model_probs = self.mix_with_uniform(model_probs, models, self.explore)

        model = self.sample_from_probs(model_probs, models)
        return model
    
class OtherGames:
    def __init__(self, pkl_folders, username='team2003-sac'):
        self.pkl_files = glob.glob(os.path.join(pkl_folders, "*.pkl"))
        random.shuffle(self.pkl_files)
        self.path_i = 0
        self.round_i = 0
        self.action_i = 0
        self.username = username
        try:
            with open(self.pkl_files[self.path_i], "rb") as f:
                self.data = pickle.load(f)
        except Exception as e:
            print("Couldn't open: ", e)
    
    def mirror_obs(self, obs):
        CENTER_X = 5
        CENTER_Y = 4
        obs = np.hstack([
                      -(obs[:2] - [CENTER_X, CENTER_Y]),
                      [obs[2]],  # the angle is already rotationally symmetric
                      -obs[2:4],
                      [obs[5]],
                      -(obs[6:8] - [CENTER_X, CENTER_Y]),
                      [obs[8]],  # the angle is already rotationally symmetric
                      -obs[9:11],
                      [obs[11]],
                      -(obs[12:14] - [CENTER_X, CENTER_Y]),
                      -obs[14:16]
                    ] + [obs[17], obs[16]])

        return obs
    
    def sample(self):
        if len(self.pkl_files) <= self.path_i:
            return None
            
        user_names = self.data["user_names"]
        my_idx = user_names.index(self.username)

        round = self.data["rounds"][self.round_i]
        
        actions = round["actions"]
        obs = round["observations"]
        rewards = round["rewards"]

        a_n = len(actions)                
        s = np.asarray(obs[self.action_i], dtype=np.float32)
        ns = np.asarray(obs[self.action_i + 1], dtype=np.float32)

        a = np.asarray(actions[self.action_i], dtype=np.float32).reshape(-1)

        r = float(rewards[self.action_i])
        if my_idx == 1:
            s = self.mirror_obs(s)
            ns = self.mirror_obs(ns)
            a = a[4:]
            r = -r
        else:
            a = a[:4]

        done = (self.action_i == a_n - 1)
        self.action_i += 1
        if done:
            self.action_i = 0
            self.round_i += 1
        if self.round_i == 3:
            self.round_i = 0
            self.path_i += 1
            try:
                with open(self.pkl_files[self.path_i], "rb") as f:
                    self.data = pickle.load(f)
            except Exception as e:
                print("Couldn't open: ", e)                

        return (s, a, r, ns, done)
    
        
                    
