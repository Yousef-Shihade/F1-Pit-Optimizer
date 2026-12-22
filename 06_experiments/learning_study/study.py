"""Matched learning study. Run from any working directory."""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "output" / "learning_study"
OUT.mkdir(exist_ok=True, parents=True)
sys.path.insert(0, str(HERE.parent))
from evaluate import policies, RaceModel, ModelInitializer, RaceEnv, fit_prior
from train_agents import SEEDS, EPISODES, FAMILIES, scenario_case, scenario_cohort
from train_agents import train_episode, rollout, Encoder, QAgent


class ShapingOnly(QAgent):
    def initial(self, key):
        return (0.0,) * 4


def training_cases(model, seed):
    for i in range(EPISODES):
        case = scenario_case(model, "train", FAMILIES[i % 3],
                             1000 + 10000 * SEEDS.index(seed) + i // 3)
        yield case.scenario, 0.03 + 0.22 * max(0, 1 - (i + 1) / 4800)


def prior_for(model):
    return ModelInitializer(model, fit_prior(model, scenario_cohort(model, "train", 128)))


def train(kind, seed):
    model = RaceModel.load()
    env = RaceEnv(model, include_pace=False)
    rng = np.random.default_rng(seed)
    if kind == "cold":
        agent = QAgent(Encoder(False), None, 0.05)
    elif kind == "shaped":
        agent = ShapingOnly(Encoder(False), prior_for(model), 0.05)
    elif kind == "dqn":
        from network import Learner
        agent = Learner(seed)
    else:
        raise ValueError(kind)
    for i, (scenario, epsilon) in enumerate(training_cases(model, seed), 1):
        if kind == "dqn":
            agent.episode(env, scenario, rng, epsilon)
        else:
            train_episode(env, agent, scenario, rng, epsilon)
        if i in (1000, 3000, 6000):
            agent.save(OUT / f"{kind}_{seed}_{i}.npz")
            print(kind, seed, i, flush=True)


if __name__ == "__main__":
    train(sys.argv[1], int(sys.argv[2]))
