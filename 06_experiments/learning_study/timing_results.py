"""Compare four matched checkpoints on validation scenarios only."""
import argparse
from itertools import product

import matplotlib
import numpy as np
import pandas as pd

from study import HERE, SEEDS, FAMILIES, RaceEnv, RaceModel, policies, rollout, scenario_case
from pace import PacePolicy, load_policy
from timing import ExactAge, checkpoint
from timing_probe import START, COUNT, probe

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CONTROL = "bins_6000"
LABELS = {"bins_6000": "Binned 6k", "bins_9000": "Binned 9k",
          "exact_6000": "Exact 6k", "exact_9000": "Exact 9k"}
COLORS = ["#59768b", "#863e87", "#00786d", "#be5d25"]
RACES = HERE / "timing_races.csv.gz"
PROBE = HERE / "timing_q.csv.gz"


def evaluate():
    model = RaceModel.load()
    agents = {}
    for kind, budget, seed in product(("bins", "exact"), (6000, 9000), SEEDS):
        cls = ExactAge if kind == "exact" else PacePolicy
        agent = cls.load(checkpoint(kind, seed, budget))
        if kind == "bins" and budget == 6000:
            original = load_policy("pace", seed, True)
            for a, b in zip(agent.weights, original.weights, strict=True):
                np.testing.assert_array_equal(a, b)
        agents[f"{kind}_{budget}", seed] = agent
    env = RaceEnv(model, include_pace=True)
    fixed = next(p for name, _, p, _ in policies(model) if name == "fixed")
    rows = []
    for family, i in product(FAMILIES, range(START, START + COUNT)):
        case = scenario_case(model, "validation", family, i)
        baseline = rollout(env, fixed, case.scenario)["seconds"]
        for (name, seed), agent in agents.items():
            run = rollout(env, agent, case.scenario)
            laps = np.flatnonzero(run["actions"]) + 1
            rows.append((family, case.seed, name, seed, baseline - run["seconds"],
                         laps[0], len(laps)))
    races = pd.DataFrame(rows, columns=["family", "case", "variant", "seed",
                                        "saved", "first", "stops"])
    compression = {"method": "gzip", "mtime": 0}
    races.to_csv(RACES, index=False, compression=compression)
    probe(model, agents).to_csv(PROBE, index=False, compression=compression)


def analyze(races, q):
    table = races.pivot(index=["family", "case"], columns=["variant", "seed"], values="saved")
    expected = {(f, 200000000 + j * 1000000 + i)
                for j, f in enumerate(FAMILIES) for i in range(START, START + COUNT)}
    if (set(table.index) != expected or set(table.columns) != set(product(LABELS, SEEDS))
            or not np.isfinite(table.values).all()):
        raise ValueError("Incomplete validation cohort")
    seeds = races.groupby(["variant", "family", "seed"])[["saved", "first", "stops"]].mean()
    seeds.to_csv(HERE / "timing_seeds.csv", float_format="%.6f")
    means = table.T.groupby(level=0).mean().T
    draws = np.random.default_rng(924).integers(COUNT, size=(3, 10000, COUNT))
    rows = []
    for name in LABELS:
        values = np.stack([means.loc[f, name].values for f in FAMILIES])
        delta = np.stack([(means[name] - means[CONTROL]).loc[f].values for f in FAMILIES])
        boot = np.take_along_axis(delta[:, None, :], draws, axis=2).mean(2)
        for f, gain, diff, samples in zip((*FAMILIES, "balanced"),
                                          [*values, values.ravel()], [*delta, delta.ravel()],
                                          [*boot, boot.mean(0)], strict=True):
            rows.append((name, f, gain.mean(), diff.mean(), *np.quantile(samples, [.025, .975])))
    effects = pd.DataFrame(rows, columns=["variant", "family", "saved", "change", "low", "high"])
    effects.to_csv(HERE / "timing_effects.csv", index=False, float_format="%.6f")
    print(effects.round(2).to_string(index=False))
    print(seeds.xs("predictable_wear", level="family").round(2))
    print(q[q.lap == 28].groupby("variant").margin.mean())
    plot(q, effects)


def plot(q, effects):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5))
    fig.subplots_adjust(top=.74, bottom=.23, left=.08, right=.97, wspace=.26)
    fig.text(.04, .91, "When does the network prefer a pit stop?", size=17,
             weight="bold", color="#173750")
    fig.text(.04, .83, "Left: positive values favor staying out on a forced medium stint. "
             "Right: positive values beat the fixed plan.")
    for i, (name, label) in enumerate(LABELS.items()):
        curve = q[q.variant == name].groupby("lap").margin.mean().loc[18:]
        left.plot(curve.index, curve, color=COLORS[i], label=label, lw=2)
        values = effects[effects.variant == name].saved.values
        right.bar(np.arange(4) + .19 * (i - 1.5), values, .18, color=COLORS[i])
    left.axvline(28, color="#555", ls="--", lw=1)
    left.set(xlabel="Lap (fixed plan pits on 28)", ylabel="Mean estimated Q gap (s)")
    right.set_xticks(range(4), ["Predictable", "Fast wear", "Safety car", "Equal mix"])
    right.set_ylabel("Mean seconds saved per race")
    for ax in (left, right):
        ax.axhline(0, color="#364655", lw=.9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    fig.legend(loc="lower center", ncol=4, frameon=False)
    fig.savefig(HERE / "timing.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluate", action="store_true")
    if parser.parse_args().evaluate:
        evaluate()
    analyze(pd.read_csv(RACES), pd.read_csv(PROBE))
