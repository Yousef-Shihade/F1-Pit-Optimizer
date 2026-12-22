"""Evaluate matched networks and summarize paired outcomes."""
import argparse

import matplotlib
import numpy as np
import pandas as pd

from study import HERE, SEEDS, FAMILIES, RaceEnv, RaceModel, policies, rollout, scenario_case
from pace import load_policy
from network import Policy

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = HERE / "pace_races.csv.gz"
N = 256


def agents(model, frozen):
    for name, seed, agent, pace in policies(model):
        if name in ("fixed", "rolling_pace"):
            yield name, seed, agent, pace
    for seed in SEEDS:
        old = HERE / "frozen" / f"dqn_{seed}_6000.npz"
        yield "original", seed, Policy.load(old), False
        for kind in ("age", "pace"):
            yield kind, seed, load_policy(kind, seed, frozen), kind == "pace"


def evaluate(frozen=True):
    model = RaceModel.load()
    cases = [scenario_case(model, "test", family, 80000 + i)
             for family in FAMILIES for i in range(N)]
    rows = []
    for name, seed, policy, pace in agents(model, frozen):
        env = RaceEnv(model, include_pace=pace)
        for case in cases:
            result = rollout(env, policy, case.scenario)
            laps = np.flatnonzero(result["actions"]) + 1
            rows.append((case.family, case.seed, name, seed, result["seconds"],
                         len(laps), laps[0], int(np.any(np.diff(laps) == 1))))
    frame = pd.DataFrame(rows, columns=["family", "case", "agent", "seed", "seconds",
                                        "stops", "first", "consecutive"])
    validate(frame)
    frame.to_csv(DATA, index=False, compression={"method": "gzip", "mtime": 0})


def validate(frame):
    table = frame.pivot(index=["family", "case"], columns=["agent", "seed"], values="seconds")
    pairs = {(a, s) for a in ("pace", "age", "original") for s in SEEDS}
    pairs.update({("fixed", 0), ("rolling_pace", 0)})
    cases = {(f, 300080000 + j * 1000000 + i)
             for j, f in enumerate(FAMILIES) for i in range(N)}
    if (set(table.columns) != pairs or set(table.index) != cases
            or not np.isfinite(table.values).all() or not (table.values > 0).all()
            or not frame.stops.isin(range(1, 6)).all()):
        raise ValueError("Incorrect paired evaluation cohort")
    return table


def analyze(frame):
    table = validate(frame)
    means = table.T.groupby(level=0).mean().T
    draws = np.random.default_rng(913).integers(N, size=(3, 10000, N))
    rows = []
    for agent, ref in [("pace", "age"), ("pace", "fixed"), ("age", "fixed"),
                       ("original", "fixed"), ("rolling_pace", "fixed")]:
        delta = means[ref] - means[agent]
        values = np.stack([delta.loc[f].values for f in FAMILIES])
        boot = np.take_along_axis(values[:, None, :], draws, axis=2).mean(axis=2)
        for family, gain, samples in zip((*FAMILIES, "balanced"),
                                         [*values, values.ravel()],
                                         [*boot, boot.mean(0)], strict=True):
            rows.append((agent, ref, family, gain.mean(), *np.quantile(samples, [.025, .975])))
    effects = pd.DataFrame(rows, columns=["agent", "reference", "family", "gain", "low", "high"])
    effects.to_csv(HERE / "pace_effects.csv", index=False, float_format="%.6f")
    data = frame.copy()
    data["saved"] = data["case"].map(means.fixed.droplevel("family")) - data.seconds
    metrics = ["saved", "stops", "first", "consecutive"]
    seeds = data.groupby(["family", "agent", "seed"])[metrics].mean()
    seeds.to_csv(HERE / "pace_seeds.csv", float_format="%.6f")
    print(effects.round(3).to_string(index=False))
    print(seeds.loc["safety_car"].round(3))
    render(effects, seeds)


def render(effects, seeds):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    fig.subplots_adjust(left=.16, right=.97, top=.74, bottom=.18, wspace=.4)
    fig.text(.04, .9, "Does recent pace improve Double DQN?", size=17, weight="bold")
    fig.text(.04, .81, "Left: positive favors pace. Right: each dot represents one "
             "training run on 256 safety-car races.")
    left, right = axes
    for i, row in enumerate(effects.iloc[:4].itertuples()):
        left.plot([row.low, row.high], [i, i], color="#336d91", lw=3)
        left.scatter(row.gain, i, color="#153653", zorder=3)
    left.set_yticks(range(4), ["Predictable wear", "Fast wear", "Safety car", "Equal mix"])
    left.set_ylim(3.5, -.5)
    left.axvline(0, ls="--", color="#374451")
    left.set_xlabel("Seconds saved vs matched age (95% interval)")
    for j, name in enumerate(["original", "age", "pace"]):
        points = seeds.loc[("safety_car", name), "stops"]
        right.scatter(points, j + np.arange(-1, 2) * .12, color="#00786d", s=50)
    right.set_yticks(range(3), ["Original", "Age", "Pace"])
    right.set_ylim(2.5, -.5)
    right.axvline(1, ls="--", color="#374451")
    right.set_xlabel("Mean stops per safety-car race")
    for ax in axes:
        ax.grid(axis="x", alpha=.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
    fig.savefig(HERE / "pace.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--retrained", action="store_true")
    args = parser.parse_args()
    if args.evaluate or args.retrained:
        evaluate(frozen=not args.retrained)
    analyze(pd.read_csv(DATA))
