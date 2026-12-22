"""Post-hoc Double DQN validation study with matched episode prefixes."""
import argparse
from itertools import product

import numpy as np
import pandas as pd

from study import (FAMILIES, HERE, OUT, SEEDS, RaceEnv, RaceModel, policies,
                   rollout, scenario_case, training_cases)
from network import Learner, Policy

GRID = tuple(product((0.0003, 0.001), (100, 250)))
BUDGETS = (1000, 3000)


def checkpoint(seed, rate, interval, budget):
    tag = "dqn" if (rate, interval) == (0.001, 250) else f"grid_{rate}_{interval}"
    return OUT / f"{tag}_{seed}_{budget}.npz"


def fit(seed):
    model = RaceModel.load()
    env = RaceEnv(model, include_pace=False)
    for rate, interval in GRID:
        if (rate, interval) == (0.001, 250):
            continue  # Reuse the original matched checkpoints.
        agent = Learner(seed, rate, interval)
        rng = np.random.default_rng(seed)
        for i, (scenario, eps) in enumerate(training_cases(model, seed), 1):
            agent.episode(env, scenario, rng, eps)
            if i in BUDGETS:
                agent.save(checkpoint(seed, rate, interval, i))
                print(seed, rate, interval, i, flush=True)
            if i == max(BUDGETS):
                break


def score():
    model = RaceModel.load()
    env = RaceEnv(model, include_pace=False)
    fixed = next(p for name, _, p, _ in policies(model) if name == "fixed")
    cases = [scenario_case(model, "validation", family, i)
             for family in FAMILIES for i in range(20000, 20064)]
    reference = [rollout(env, fixed, c.scenario)["seconds"] for c in cases]
    records = []
    for (rate, interval), seed, budget in product(GRID, SEEDS, BUDGETS):
        agent = Policy.load(checkpoint(seed, rate, interval, budget))
        for case, baseline in zip(cases, reference, strict=True):
            result = rollout(env, agent, case.scenario)
            records.append((rate, interval, seed, budget, case.family, case.seed,
                            baseline - result["seconds"], np.count_nonzero(result["actions"])))
    data = pd.DataFrame(records, columns=["rate", "interval", "seed", "budget",
                                          "family", "case", "saved", "stops"])
    grouped = data.groupby(["rate", "interval", "seed", "budget", "family"])
    summary = grouped[["saved", "stops"]].mean().reset_index()
    summary.to_csv(HERE / "sensitivity.csv", index=False, float_format="%.8f")
    print(summary.groupby(["rate", "interval", "budget"]).saved.mean())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, choices=SEEDS)
    args = parser.parse_args()
    if args.train is None:
        score()
    else:
        fit(args.train)
