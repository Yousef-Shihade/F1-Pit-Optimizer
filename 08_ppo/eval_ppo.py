"""Evaluate frozen PPO policies on the paired test races of the final study.

Compares PPO with the fixed schedule, the rolling pace planner and the matched
6k-episode pace-aware Double DQN, using the same test scenarios (seeds from
600000) and the same paired bootstrap as the rest of the project.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ppo import PPOPolicy, STUDY  # noqa: F401  (sets the import paths)
from study import FAMILIES, RaceEnv, RaceModel, policies, rollout, scenario_case
from final_eval import DATA, START, read
from train_ppo import checkpoint
from final_train import RUNS

HERE = Path(__file__).resolve().parent


def race_times(seeds, n, split="test", tag=""):
    model = RaceModel.load()
    cases = [scenario_case(model, split, f, START + i) for f in FAMILIES for i in range(n)]
    rows = []
    for name, seed, agent, pace in policies(model):
        if name in ("fixed", "rolling_pace"):
            env = RaceEnv(model, include_pace=pace)
            rows += [(c.family, c.seed, name, seed, rollout(env, agent, c.scenario)["seconds"])
                     for c in cases]
    env = RaceEnv(model, include_pace=True)
    for seed in seeds:
        agent = PPOPolicy.load(checkpoint(seed, tag))
        rows += [(c.family, c.seed, "ppo", seed, rollout(env, agent, c.scenario)["seconds"])
                 for c in cases]
        print("ppo", seed, "scored", flush=True)
    return pd.DataFrame(rows, columns=["family", "case", "agent", "seed", "seconds"])


def dqn_times(cases):
    """Matched 6k-episode pace-aware Double DQN from the final study."""
    data = read(DATA)
    data = data[data.agent.eq("bins")].groupby(["family", "case"]).seconds.mean()
    return data.reindex(cases).dropna()


def bootstrap(values, rng, reps=4000):
    draws = rng.choice(values, (reps, len(values)))
    return np.percentile(draws.mean(1), [2.5, 97.5])


def summarize(times, n, split="test", rng=np.random.default_rng(0)):
    table = times.groupby(["family", "case", "agent"]).seconds.mean().unstack()
    dqn = dqn_times(table.index) if split == "test" else None
    if split == "test":
        table["dqn_6k"] = dqn
    rows = []
    for other in ("rolling_pace", "dqn_6k", "ppo"):
        if other not in table:
            continue
        saved = {f: (table.loc[f, "fixed"] - table.loc[f, other]).dropna() for f in FAMILIES}
        if any(len(v) < n for v in saved.values()):
            continue
        mix = sum(saved[f].to_numpy() for f in FAMILIES) / 3
        for name, values in [*saved.items(), ("equal_mix", pd.Series(mix))]:
            lo, hi = bootstrap(values.to_numpy(), rng)
            rows.append((other, name, values.mean(), lo, hi))
    return pd.DataFrame(rows, columns=["strategy", "family", "saved_vs_fixed", "ci_low", "ci_high"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="*", type=int, default=list(RUNS[:4]))
    parser.add_argument("--races", type=int, default=256, help="races per family")
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    times = race_times(args.seeds, args.races, args.split, args.tag)
    summary = summarize(times, args.races, args.split)
    summary.to_csv(HERE / f"ppo{args.tag}_{args.split}_effects.csv", index=False)
    print(summary.round(2).to_string(index=False))
