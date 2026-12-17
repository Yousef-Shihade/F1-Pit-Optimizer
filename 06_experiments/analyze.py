"""Paired inference and diagnostic plots for the frozen test cohort."""
from pathlib import Path

import matplotlib
import argparse
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

STAGE = Path(__file__).resolve().parent
ARTIFACTS = STAGE / "artifacts"
FIGURES = STAGE / "figures"
LABELS = {
    "rolling_age": "Rolling age", "rolling_pace": "Rolling pace",
    "q_age": "Q age", "q_pace": "Q pace", "q_pace_full": "Q pace · 6k",
}
COLORS = ["#6e879c", "#2b506d", "#ba642e", "#168778", "#795792"]


def validate_pairs(frame):
    """Require the complete protocol v1 design before averaging over seeds."""
    keys = ["condition", "family", "scenario", "strategy", "seed"]
    if frame.duplicated(keys).any() or not np.isfinite(frame.seconds).all():
        raise ValueError("Duplicate rollout or nonfinite time")
    if not frame.actions.str.fullmatch("[0-3]{61}0").fillna(False).all():
        raise ValueError("Invalid action sequence")
    expected = set()
    for index, family in enumerate(("predictable_wear", "fast_wear", "safety_car")):
        conditions = ["nominal"]
        if family == "safety_car":
            conditions.extend(["SC -8 s", "SC +8 s", "Soft +50%"])
        for condition in conditions:
            for replicate in range(128):
                scenario = 300_000_000 + index * 1_000_000 + replicate
                for strategy in ("fixed", *LABELS):
                    seeds = (17, 29, 43) if strategy.startswith("q_") else (0,)
                    for seed in seeds:
                        expected.add((condition, family, scenario, strategy, seed))
    observed = set(frame[keys].itertuples(index=False, name=None))
    if observed != expected:
        raise ValueError("Unexpected or missing scenario, strategy or training seed")


def comparisons(frame):
    validate_pairs(frame)
    rng = np.random.default_rng(606)
    records = []
    behavior = []
    for (condition, family), group in frame.groupby(["condition", "family"]):
        times = group.pivot_table(index="scenario", columns="strategy", values="seconds")
        if times.isna().any().any() or len(times) != 128:
            raise ValueError("Incomplete scenario pairing")
        draws = rng.integers(len(times), size=(5000, len(times)))
        for strategy in LABELS:
            rows = group.loc[group.strategy.eq(strategy)]
            fixed = group.loc[group.strategy.eq("fixed")].set_index("scenario")
            same = rows.actions.eq(rows.scenario.map(fixed.actions))
            behavior.append({
                "condition": condition, "family": family, "strategy": strategy,
                "different_schedule_fraction": 1 - same.mean(),
                **rows[["first_stop", "stops", "SOFT", "MEDIUM", "HARD"]].mean().to_dict(),
            })
            for reference in ("fixed", "rolling_age", "rolling_pace", "q_age"):
                if strategy == reference:
                    continue
                gain = (times[reference] - times[strategy]).to_numpy()
                low, high = np.quantile(gain[draws].mean(axis=1), [0.025, 0.975])
                seed_means = (rows.scenario.map(times[reference]) - rows.seconds).groupby(
                    rows.seed
                ).mean()
                records.append({
                    "condition": condition, "family": family, "strategy": strategy,
                    "reference": reference, "mean": gain.mean(), "low": low, "high": high,
                    "median": np.median(gain), "p05": np.quantile(gain, 0.05),
                    "win_fraction": (gain > 1e-8).mean(),
                    "seed_min": seed_means.min(), "seed_max": seed_means.max(),
                })
    pd.DataFrame(behavior).to_csv(ARTIFACTS / "behavior.csv", index=False)
    results = pd.DataFrame(records)
    results.to_csv(ARTIFACTS / "comparisons.csv", index=False)
    return results.loc[results.reference.eq("fixed")]


def plot_results(results, simulation_only=False):
    nominal = results.loc[results.condition.eq("nominal")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained", sharey=True)
    for ax, family in zip(axes, ["predictable_wear", "fast_wear", "safety_car"]):
        rows = nominal.loc[nominal.family.eq(family)].set_index("strategy")
        ax.axvline(0, color="#777777", linestyle="--", linewidth=1)
        for i, (strategy, color) in enumerate(zip(LABELS, COLORS)):
            row = rows.loc[strategy]
            ax.hlines(i, row.low, row.high, color=color, linewidth=2)
            ax.scatter(row["mean"], i, color=color, s=48)
        ax.set_yticks(range(len(LABELS)), LABELS.values())
        ax.set(title=family.replace("_", " ").capitalize(), xlabel="Seconds saved")
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(y=0.16)
    axes[0].invert_yaxis()
    fig.suptitle("Held-out gains over the fixed schedule  |  95% paired intervals",
                 fontweight="bold")
    fig.savefig(FIGURES / "test_gains.png", dpi=155)
    plt.close(fig)

    if simulation_only:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    matrix = results.loc[results.family.eq("safety_car")].pivot(
        index="strategy", columns="condition", values="mean"
    ).loc[list(LABELS), ["SC -8 s", "nominal", "SC +8 s", "Soft +50%"]]
    bound = np.abs(matrix.to_numpy()).max()
    axes[0].imshow(matrix, cmap="RdBu", vmin=-bound, vmax=bound, aspect="auto")
    for (i, j), value in np.ndenumerate(matrix.to_numpy()):
        axes[0].text(j, i, f"{value:+.2f}", ha="center", va="center",
                     color="white" if abs(value) > bound * 0.6 else "#152233")
    axes[0].set_xticks(range(4), matrix.columns)
    axes[0].set_yticks(range(5), LABELS.values())
    axes[0].set_title("Safety-car races · seconds saved vs. fixed")
    replay = pd.read_csv(STAGE / "output/replay.csv")
    for column, label, color in [("raw_prediction", "Zero-shot", "#65869e"),
                                 ("causal_prediction", "Adjusted", "#ba642e")]:
        axes[1].scatter(replay.driver_number.astype(str),
                        replay[column] - replay.lap_duration, label=label, color=color)
    axes[1].set(title="Singapore 2025 · recorded strategies", xlabel="Driver number",
                ylabel="Predicted minus observed time (s)", ylim=(0, None))
    axes[1].legend(frameon=False, loc="lower right", ncols=2)
    axes[1].spines[["top", "right"]].set_visible(False)
    fig.savefig(FIGURES / "sensitivity_replay.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulation-only", action="store_true",
                        help="Skip the combined sensitivity and historical replay plot.")
    args = parser.parse_args()
    FIGURES.mkdir(exist_ok=True)
    races = pd.read_csv(STAGE / "output/races.csv", dtype={"actions": str})
    plot_results(comparisons(races), args.simulation_only)
