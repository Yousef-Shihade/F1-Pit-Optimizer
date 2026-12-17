"""Measure the contribution of TD updates against the frozen starting policy."""
from dataclasses import replace
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluate import (
    ARTIFACTS, OUTPUT, PER_FAMILY, STAGE, TRAINING, ModelInitializer, QAgent,
    RaceEnv, RaceModel, fit_prior, policies, rollout, scenario_cohort,
)
from q_learning import Encoder


def main():
    model = RaceModel.load()
    agents = list(policies(model))
    report = json.loads((TRAINING / "artifacts/training_summary.json").read_text())
    prior = fit_prior(model, scenario_cohort(model, "train", 128))
    initializer = ModelInitializer(model, prior)
    # Initial Q rows have no dependence on pace, so both variants share a policy.
    start = QAgent(Encoder(False, report["age_width"]), initializer)
    env = RaceEnv(model)
    records = []
    phase_records = []
    for case in scenario_cohort(model, "test", PER_FAMILY):
        reference = rollout(env, start, case.scenario)
        if case.family == "safety_car":
            green = replace(case.scenario, phases=np.zeros_like(case.scenario.phases))
            for name, seed, agent, pace in agents:
                world = RaceEnv(model, include_pace=pace)
                with_flags = rollout(world, agent, case.scenario)
                without_flags = rollout(world, agent, green)
                phase_records.append({
                    "scenario": case.seed, "strategy": name, "seed": seed,
                    "flagged": with_flags["seconds"], "green": without_flags["seconds"],
                    "changed": with_flags["actions"] != without_flags["actions"],
                })
        for name, seed, agent, pace in agents:
            if not isinstance(agent, QAgent):
                continue
            result = rollout(RaceEnv(model, include_pace=pace), agent, case.scenario)
            records.append({
                "family": case.family, "scenario": case.seed, "strategy": name,
                "seed": seed, "seconds": result["seconds"],
                "gain": reference["seconds"] - result["seconds"],
                "changed": reference["actions"] != result["actions"],
            })
    data = pd.DataFrame(records)
    original = pd.read_csv(OUTPUT / "races.csv", float_precision="round_trip")
    original = original.loc[original.condition.eq("nominal") & original.seed.ne(0)]
    keys = ["family", "scenario", "strategy", "seed"]
    pd.testing.assert_series_equal(
        data.set_index(keys).seconds.sort_index(),
        original.set_index(keys).seconds.sort_index(), check_exact=True,
    )
    rng = np.random.default_rng(606)
    rows = []
    for (family, strategy), group in data.groupby(["family", "strategy"]):
        gains = group.groupby("scenario").gain.mean().to_numpy()
        samples = rng.choice(gains, size=(5000, len(gains)))
        low, high = np.quantile(samples.mean(axis=1), [0.025, 0.975])
        rows.append({"family": family, "strategy": strategy,
                     "mean": gains.mean(), "low": low, "high": high,
                     "changed_fraction": group.changed.mean()})
    summary = pd.DataFrame(rows)
    summary.to_csv(ARTIFACTS / "learning_effect.csv", index=False)
    print(summary.round(3).to_string(index=False))
    phase_contrast(pd.DataFrame(phase_records))
    fig, ax = plt.subplots(figsize=(8.5, 4.3), layout="constrained")
    for index, (strategy, label, color) in enumerate([
        ("q_age", "Age", "#ba642e"), ("q_pace", "Pace", "#168778"),
        ("q_pace_full", "Pace at 6k", "#795792"),
    ]):
        subset = summary.loc[summary.strategy.eq(strategy)].set_index("family")
        subset = subset.loc[["predictable_wear", "fast_wear", "safety_car"]]
        y = np.arange(3) + (index - 1) * 0.19
        ax.hlines(y, subset.low, subset.high, color=color, linewidth=2)
        ax.scatter(subset["mean"], y, label=label, color=color)
    ax.axvline(0, color="gray", linestyle="--")
    ax.set_yticks(range(3), ["Predictable wear", "Fast wear", "Safety car"])
    ax.invert_yaxis()
    ax.set(xlabel="Seconds saved over initialization · paired 95% intervals",
           title="What did training add to the starting policy?")
    ax.legend(loc="upper left", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(STAGE / "figures/learning_effect.png", dpi=150)
    plt.close(fig)


def phase_contrast(frame):
    """Hold wear and noise constant while removing all caution windows."""
    times = frame.groupby(["scenario", "strategy"])[["flagged", "green"]].mean()
    penalty = (times.flagged - times.green).unstack()
    effect = penalty.rsub(penalty.fixed, axis=0).drop(columns="fixed")
    rng = np.random.default_rng(607)
    indices = rng.integers(len(effect), size=(5000, len(effect)))
    means = effect.to_numpy()[indices].mean(axis=1)
    summary = pd.DataFrame({
        "extra_gain_with_flags": effect.mean(),
        "low": np.quantile(means, 0.025, axis=0),
        "high": np.quantile(means, 0.975, axis=0),
        "schedule_changed": frame.groupby("strategy").changed.mean().loc[effect.columns],
    })
    summary.to_csv(ARTIFACTS / "phase_contrast.csv")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
