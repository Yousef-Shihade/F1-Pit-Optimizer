"""Independent training runs and matched policy rollouts."""
import argparse

import numpy as np
import pandas as pd

from study import (HERE, OUT, FAMILIES, Encoder, QAgent, RaceEnv, RaceModel,
                   prior_for, rollout, scenario_case, train_episode)

SEEDS = tuple(range(701, 713))
COUNTS = dict(zip(FAMILIES, (512, 512, 2048), strict=True))


def run(seed):
    model = RaceModel.load()
    env = RaceEnv(model, include_pace=False)
    prior = prior_for(model)
    agent = QAgent(Encoder(False, 3), prior, 0.05)
    if seed:
        start = 100000 + 2000 * SEEDS.index(seed)
        rng = np.random.default_rng(seed)
        for i in range(6000):
            case = scenario_case(model, "train", FAMILIES[i % 3], start + i // 3)
            eps = 0.03 + (0.25 - 0.03) * max(0, 1 - (i + 1) / 4800)
            train_episode(env, agent, case.scenario, rng, eps)
        agent.save(OUT / f"replica_{seed}.npz")
        print("Trained", seed, flush=True)
    rows = []
    for family, count in COUNTS.items():
        for i in range(count):
            case = scenario_case(model, "test", family, 50000 + i)
            result = rollout(env, agent, case.scenario)
            stops = "|".join(f"{lap}-{a}" for lap, a in enumerate(result["actions"], 1) if a)
            rows.append((family, case.seed, seed, result["seconds"], stops))
    pd.DataFrame(rows, columns=["family", "case", "seed", "seconds", "stops"]).to_csv(
        OUT / f"replica_{seed}.csv", index=False)
    print("Scored", seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seeds", type=int, nargs="+", choices=(0, *SEEDS))
    for value in parser.parse_args().seeds:
        run(value)
