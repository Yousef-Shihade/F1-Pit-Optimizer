"""CPU Double DQN with masked actions and portable NumPy inference."""
from copy import deepcopy
from functools import lru_cache

import numpy as np
from q_learning import Encoder

ENCODER = Encoder(False)


@lru_cache(maxsize=65536)
def features(key):
    remaining, compound, age, s, m, h, used, phase, _ = key
    return np.array([
        remaining / 62, age / 21, s / 2, m / 2, h / 2,
        *(compound == i for i in range(3)),
        *(bool(used & (1 << i)) for i in range(3)),
        *(phase == i for i in range(3)),
    ], dtype=np.float32)


class Policy:
    outputs = 4
    width = 14

    def __init__(self, weights):
        shapes = [(64, self.width), (64,), (64, 64), (64,), (self.outputs, 64), (self.outputs,)]
        if [w.shape for w in weights] != shapes or any(
            not np.isfinite(w).all() for w in weights
        ):
            raise ValueError("Invalid Double DQN parameters")
        self.weights = weights

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            return cls([archive[f"arr_{i}"] for i in range(6)])

    def values(self, x):
        w, b, v, c, u, d = self.weights
        hidden = np.maximum(x @ w.T + b, 0)
        return np.maximum(hidden @ v.T + c, 0) @ u.T + d

    def encode(self, observation):
        return features(ENCODER.key(observation))

    def reference(self, model, lap, observation):
        return 100.0

    def choose(self, observation, mask):
        q = self.values(self.encode(observation))
        return int(np.argmax(np.where(mask, q, -np.inf)))


def targets(online, target, legal, reward):
    best = online.masked_fill(~legal, -float("inf")).argmax(1, keepdim=True)
    future = target.gather(1, best).squeeze(1)
    return reward + future.masked_fill(~legal.any(1), 0)


class Learner(Policy):
    def __init__(self, seed, learning_rate=0.001, target_interval=250):
        self.target_interval = target_interval
        import torch
        from torch import nn

        torch.set_num_threads(1)
        torch.manual_seed(seed)
        self.online = nn.Sequential(nn.Linear(self.width, 64), nn.ReLU(),
                                    nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 4))
        self.online = self.configure(self.online)
        super().__init__([p.detach().numpy() for p in self.online.parameters()])
        self.target = deepcopy(self.online).requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=learning_rate)
        self.replay = np.empty((65536, 2 * self.width + 6), dtype=np.float32)
        self.rng = np.random.default_rng(seed + 1000)
        self.steps = self.updates = 0

    def configure(self, model):
        return model

    def update(self):
        import torch

        idx = self.rng.integers(min(self.steps, len(self.replay)), size=128)
        batch = torch.from_numpy(self.replay[idx])
        x, action, reward, nxt, mask = batch.split([self.width, 1, 1, self.width, 4], dim=1)
        with torch.no_grad():
            y = targets(self.online(nxt), self.target(nxt), mask.bool(), reward[:, 0])
        prediction = self.online(x).gather(1, action.long())[:, 0]
        loss = torch.nn.functional.smooth_l1_loss(prediction, y)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(), 10, error_if_nonfinite=True)
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.target_interval == 0:
            self.target.load_state_dict(self.online.state_dict())

    def episode(self, env, scenario, rng, epsilon):
        obs, info = env.reset(options={"scenario": scenario})
        for lap in range(62):
            x = self.encode(obs)
            reference = self.reference(env.model, lap + 1, obs)
            mask = info["action_mask"]
            if rng.random() < epsilon:
                legal = np.flatnonzero(mask)
                action = int(legal[rng.integers(len(legal))])
            else:
                action = int(np.argmax(np.where(mask, self.values(x), -np.inf)))
            obs, reward, done, truncated, info = env.step(action)
            if truncated or done != (lap == 61) or done == bool(info["action_mask"].any()):
                raise ValueError("Inconsistent termination or action mask")
            row = self.replay[self.steps % len(self.replay)]
            n = self.width
            row[:n], row[n], row[n + 1] = x, action, (reward + reference) / 30
            row[n + 2:-4], row[-4:] = self.encode(obs), info["action_mask"]
            self.steps += 1
            if self.steps >= 2048 and self.steps % 16 == 0:
                self.update()

    def save(self, path):
        np.savez_compressed(path, *self.weights)
