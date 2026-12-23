"""Lecture 10 additive dueling architecture with matched Double DQN training."""
import sys

import numpy as np

from study import FAMILIES, RaceEnv, RaceModel, scenario_case
from final_train import FROZEN, RUNS
from pace import PacePolicy, PaceLearner


class DuelingPolicy(PacePolicy):
    outputs = 5

    def values(self, x):
        raw = super().values(x)
        return raw[..., :4] + raw[..., 4:]


class DuelingLearner(DuelingPolicy, PaceLearner):
    def configure(self, model):
        import torch
        from torch import nn

        class Combine(nn.Module):
            def forward(self, raw):
                return raw[..., :4] + raw[..., 4:]

        # Pack the four advantage rows and scalar value row into one matrix.
        head = nn.Linear(64, 5)
        with torch.no_grad():
            head.weight[:4].copy_(model[-1].weight)
            head.bias[:4].copy_(model[-1].bias)
            head.weight[4].zero_()
            head.bias[4].zero_()
        return nn.Sequential(*list(model.children())[:-1], head, Combine())


def checkpoint(seed):
    return FROZEN / f"dueling_{seed}.npz"


def train(seed):
    model = RaceModel.load()
    env = RaceEnv(model, include_pace=True)
    agent = DuelingLearner(seed, learning_rate=0.0003)
    base = PaceLearner(seed, learning_rate=0.0003)
    for original, new in zip(base.weights, agent.weights, strict=True):
        np.testing.assert_array_equal(original, new[:len(original)])
    del base
    start = 400000 + 2000 * RUNS.index(seed)
    rng = np.random.default_rng(seed)
    for i in range(6000):
        scenario = scenario_case(model, "train", FAMILIES[i % 3], start + i // 3).scenario
        epsilon = 0.03 + 0.22 * max(0, 1 - (i + 1) / 4800)
        agent.episode(env, scenario, rng, epsilon)
        if (i + 1) % 2000 == 0:
            print(seed, i + 1, flush=True)
    if agent.steps != 372000:
        raise ValueError("Unexpected training budget")
    agent.save(checkpoint(seed))


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        train(int(arg))
