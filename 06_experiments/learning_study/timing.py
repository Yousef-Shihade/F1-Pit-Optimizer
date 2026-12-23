"""Matched tire age and training duration study."""
import argparse

import numpy as np

from study import OUT, SEEDS, FAMILIES, RaceEnv, RaceModel, scenario_case, training_cases
from pace import PacePolicy, PaceLearner


class ExactAge(PacePolicy):
    def encode(self, observation):
        vector = super().encode(observation)
        vector[1] = observation["tyre_age"] / 62
        return vector


class ExactLearner(ExactAge, PaceLearner):
    """Replace the age bin with normalized completed laps."""


def checkpoint(kind, seed, budget):
    return OUT / f"timing_{kind}_{seed}_{budget}.npz"


def cases(model, seed):
    yield from training_cases(model, seed)
    for i in range(3000):
        index = 200000 + 1000 * SEEDS.index(seed) + i // 3
        yield scenario_case(model, "train", FAMILIES[i % 3], index).scenario, 0.03


def train(kind, seed):
    model = RaceModel.load()
    env = RaceEnv(model, include_pace=True)
    cls = ExactLearner if kind == "exact" else PaceLearner
    agent = cls(seed, learning_rate=0.0003)
    rng = np.random.default_rng(seed)
    for i, (scenario, epsilon) in enumerate(cases(model, seed), 1):
        agent.episode(env, scenario, rng, epsilon)
        if i in (6000, 9000):
            agent.save(checkpoint(kind, seed, i))
        if i % 3000 == 0:
            print(kind, seed, i, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("exact", "bins"))
    parser.add_argument("seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    train(args.kind, args.seed)
