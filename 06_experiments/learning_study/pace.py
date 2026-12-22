"""Matched pace ablation with phase-adjusted rewards."""
import argparse
import json

import numpy as np

from study import HERE, OUT, SEEDS, RaceEnv, RaceModel, training_cases
from evaluate import verify
from network import Learner, Policy
from race_model import PHASES


class PacePolicy(Policy):
    width = 16

    def encode(self, observation):
        x = np.empty(self.width, dtype=np.float32)
        x[:14] = super().encode(observation)
        available = observation.get("pace_available", 0)
        x[14] = observation["recent_pace_residual"][0] / 2 if available else 0
        x[15] = available
        return x

    def reference(self, model, lap, observation):
        phase = PHASES[observation["track_phase"]]
        base = model.green_pace(lap, "MEDIUM", 0)
        return base * model.phase_multipliers[phase] + (model.start_penalty if lap == 1 else 0)


class PaceLearner(PacePolicy, Learner):
    """Use identical network sizes for both information conditions."""


def path(kind, seed, frozen=True):
    folder = HERE / "frozen" if frozen else OUT
    return folder / f"phase_{kind}_{seed}.npz"


def load_policy(kind, seed, frozen):
    file = path(kind, seed, frozen)
    if frozen:
        hashes = json.loads((file.parent / "phase_sha256.json").read_text())
        verify(file, hashes[file.name])
    return PacePolicy.load(file)


def train(kind, seed):
    model = RaceModel.load()
    env = RaceEnv(model, include_pace=kind == "pace")
    agent = PaceLearner(seed, learning_rate=0.0003)
    rng = np.random.default_rng(seed)
    for i, (scenario, epsilon) in enumerate(training_cases(model, seed), 1):
        agent.episode(env, scenario, rng, epsilon)
        if i % 1500 == 0:
            print(kind, seed, i, flush=True)
    agent.save(path(kind, seed, frozen=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["age", "pace"])
    parser.add_argument("seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    train(args.kind, args.seed)
