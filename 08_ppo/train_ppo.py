"""Train PPO on the same 6,000 race scenarios as the matched Double DQN runs."""
import argparse
from pathlib import Path

import numpy as np

from ppo import PPOLearner, STUDY  # noqa: F401  (sets the import paths)
from study import FAMILIES, RaceEnv, RaceModel, scenario_case
from final_train import RUNS

HERE = Path(__file__).resolve().parent
FROZEN = HERE / "frozen"


def checkpoint(seed, tag=""):
    return FROZEN / f"ppo{tag}_{seed}.npz"


def train(seed, episodes=6000, per_update=24, verbose=True, **options):
    model = RaceModel.load()
    env = RaceEnv(model, include_pace=True)
    agent = PPOLearner(seed, **options)
    start = 400000 + 2000 * RUNS.index(seed)
    for first in range(0, episodes, per_update):
        races, times = [], []
        for i in range(first, min(first + per_update, episodes)):
            scenario = scenario_case(model, "train", FAMILIES[i % 3], start + i // 3).scenario
            rows, seconds = agent.play(env, scenario)
            races.append(rows)
            times.append(seconds)
        stats = agent.learn(races)
        if verbose and (first // per_update) % 25 == 0:
            print(f"seed {seed} episode {first + len(races)} mean race "
                  f"{np.mean(times):.1f}s entropy {stats['entropy']:.3f}", flush=True)
    return agent


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seeds", nargs="*", type=int, default=list(RUNS[:4]))
    parser.add_argument("--episodes", type=int, default=6000)
    parser.add_argument("--entropy", type=float, default=0.01)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    FROZEN.mkdir(exist_ok=True)
    for seed in args.seeds:
        train(seed, args.episodes, entropy=args.entropy).save(checkpoint(seed, args.tag))
