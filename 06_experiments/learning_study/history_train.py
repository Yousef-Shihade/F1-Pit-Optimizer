"""Longer within-stint observations for the existing dueling learner."""
import argparse
from collections import deque
from math import sqrt

import numpy as np
from gymnasium import spaces

from budget_train import SEEDS, FROZEN, RaceEnv, RaceModel, FAMILIES, scenario_case
from network import ENCODER, features
from dueling import DuelingLearner, DuelingPolicy

WINDOW = 9


def summary(values):
    n = len(values)
    if not n:
        return np.zeros(4, dtype=np.float32)
    mean = sum(values) / n
    spread = sqrt(sum((x - mean) ** 2 for x in values) / n)
    trend = 0.0
    if n > 3:
        trend = sum(values[-3:]) / 3 - sum(values[:-3]) / (n - 3)
    return np.array([mean / 2, trend / 2, spread, n / WINDOW], dtype=np.float32)


class HistoryEnv(RaceEnv):
    def __init__(self, model):
        super().__init__(model, include_pace=True)
        self.observation_space.spaces["history"] = spaces.Box(
            -np.inf, np.inf, shape=(4,), dtype=np.float32)

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self._recent_pace = deque(maxlen=WINDOW)
        return obs, info

    def _observation(self):
        obs = super()._observation()
        values = list(self._recent_pace)
        if len(values) > 3:
            short = sum(values[-3:]) / 3
            obs["recent_pace_residual"][0] = max(-20, min(20, short))
        obs["history"] = summary(values)
        return obs


class HistoryPolicy(DuelingPolicy):
    width = 20

    def encode(self, observation):
        x = np.empty(20, dtype=np.float32)
        x[:14] = features(ENCODER.key(observation))
        x[14] = observation["recent_pace_residual"][0] / 2
        x[15] = observation["pace_available"]
        x[16:] = observation["history"]
        return x


class HistoryLearner(HistoryPolicy, DuelingLearner):
    def __init__(self, seed):
        super().__init__(seed, learning_rate=0.0003)
        base = DuelingLearner(seed, learning_rate=0.0003)
        self.weights[0][:, :16] = base.weights[0]
        self.weights[0][:, 16:] = 0
        for dest, src in zip(self.weights[1:], base.weights[1:], strict=True):
            np.copyto(dest, src)
        self.target.load_state_dict(self.online.state_dict())


def checkpoint(seed):
    return FROZEN / f"history_{seed}.npz"


def train(seed):
    model = RaceModel.load()
    env = HistoryEnv(model)
    agent = HistoryLearner(seed)
    rng = np.random.default_rng(seed)
    start = 500000 + 16000 * SEEDS.index(seed)
    for i in range(24000):
        case = scenario_case(model, "train", FAMILIES[i % 3], start + i // 3)
        eps = 0.03 + 0.22 * max(0, 1 - (i + 1) / 4800)
        agent.episode(env, case.scenario, rng, eps)
        if (i + 1) % 6000 == 0:
            print(seed, i + 1, flush=True)
    agent.save(checkpoint(seed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=SEEDS)
    train(parser.parse_args().seed)
