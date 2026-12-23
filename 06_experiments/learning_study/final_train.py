"""Independent matched Double DQN training for the locked comparison."""
import sys

import numpy as np

from study import HERE, FAMILIES, RaceEnv, RaceModel, scenario_case
from timing import ExactLearner, PaceLearner

RUNS = tuple(range(1101, 1113))
KINDS = ("bins", "exact")
FROZEN = HERE / "frozen"


def file(kind, seed):
    return FROZEN / f"final_{kind}_{seed}.npz"


def train(seed):
    model = RaceModel.load()
    env = RaceEnv(model, include_pace=True)
    agents = [cls(seed, learning_rate=0.0003) for cls in (PaceLearner, ExactLearner)]
    for a, b in zip(agents[0].weights, agents[1].weights, strict=True):
        np.testing.assert_array_equal(a, b)
    streams = [np.random.default_rng(seed) for _ in agents]
    start = 400000 + 2000 * RUNS.index(seed)
    for i in range(6000):
        sc = scenario_case(model, "train", FAMILIES[i % 3], start + i // 3).scenario
        epsilon = 0.03 + 0.22 * max(0, 1 - (i + 1) / 4800)
        for agent, rng in zip(agents, streams, strict=True):
            agent.episode(env, sc, rng, epsilon)
        if (i + 1) % 1500 == 0:
            print(seed, i + 1, flush=True)
    for kind, agent in zip(KINDS, agents, strict=True):
        assert agent.steps == 372000
        agent.save(file(kind, seed))


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        train(int(arg))
