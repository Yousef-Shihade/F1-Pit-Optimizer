"""Matched validation grid for the shared Q-learning hyperparameters."""

from itertools import product
import hashlib
import json

import matplotlib
import numpy as np
import pandas as pd

from train_agents import (
    STAGE, SEEDS, VARIANTS, EPISODES, ModelInitializer, FixedSchedule,
    RollingPlanner, RaceModel, DEFAULT_MODEL, PROTOCOL_VERSION,
    fit_prior, initial_state, run_validation, scenario_cohort, train_run,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt


RATES = (0.05, 0.10)
AGE_WIDTHS = (3, 5)
TUNING_EPISODES = 3000
TUNING_SEEDS = SEEDS[:2]


def main() -> None:
    model = RaceModel.load()
    prior = fit_prior(model, scenario_cohort(model, "train", 128))
    initializer = ModelInitializer(model, prior)
    fixed = FixedSchedule(initializer.planner.schedule(initial_state()))
    baseline, _ = run_validation(model, fixed, RollingPlanner(model, prior))
    fixed_seconds = baseline.loc[baseline.strategy.eq("fixed")].set_index("seed").seconds
    cohort = scenario_cohort(model, "validation", 64)
    records = []
    for rate, width in product(RATES, AGE_WIDTHS):
        print(f"Tuning learning_rate={rate}, age_width={width}", flush=True)
        directory = STAGE / "output" / "tuning" / f"rate_{rate}_width_{width}"
        directory.mkdir(parents=True, exist_ok=True)
        for index, seed in enumerate(TUNING_SEEDS):
            for variant in VARIANTS:
                _, scores = train_run(
                    model, initializer, fixed, variant, seed, index, cohort,
                    fixed_seconds, directory, TUNING_EPISODES,
                    (TUNING_EPISODES,), rate, width, EPISODES,
                )
                records.extend({**score, "learning_rate": rate, "age_width": width}
                               for score in scores)

    scores = pd.DataFrame(records)
    means = scores.groupby(["learning_rate", "age_width"])["mean_saved_seconds"].mean()
    rate, width = means.idxmax()
    report = {
        "protocol_version": PROTOCOL_VERSION,
        "model_sha256": hashlib.sha256(DEFAULT_MODEL.read_bytes()).hexdigest(),
        "episodes_per_trial": TUNING_EPISODES,
        "seeds": list(TUNING_SEEDS),
        "learning_rates": list(RATES), "age_widths": list(AGE_WIDTHS),
        "exploration_schedule_episodes": EPISODES,
        "selected_learning_rate": float(rate), "selected_age_width": int(width),
        "grid_mean_savings": [
            {"learning_rate": float(rate), "age_width": int(width),
             "mean_saved_seconds": float(mean)}
            for (rate, width), mean in means.items()
        ],
        "trial_scores": records,
    }
    artifacts = STAGE / "artifacts"
    figures = STAGE / "figures"
    artifacts.mkdir(exist_ok=True)
    figures.mkdir(exist_ok=True)
    (artifacts / "tuning_summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    scores.to_csv(artifacts / "tuning_scores.csv", index=False)
    matrix = means.unstack().reindex(index=RATES, columns=AGE_WIDTHS)
    fig, ax = plt.subplots(figsize=(6.5, 4.4), layout="constrained")
    bound = max(0.1, float(np.abs(matrix.to_numpy()).max()))
    chart = ax.imshow(matrix, cmap="RdBu", vmin=-bound, vmax=bound, aspect="auto")
    for i, candidate_rate in enumerate(RATES):
        for j, candidate_width in enumerate(AGE_WIDTHS):
            value = matrix.loc[candidate_rate, candidate_width]
            label = f"{value:+.2f} s"
            if (candidate_rate, candidate_width) == (rate, width):
                label += "\nSelected"
            ax.text(j, i, label, ha="center", va="center", fontweight="bold",
                    color="white" if abs(value) > 0.6 * bound else "#222222")
    ax.set_xticks(range(len(AGE_WIDTHS)), AGE_WIDTHS)
    ax.set_yticks(range(len(RATES)), RATES)
    ax.set(xlabel="Tire age bin width (laps)", ylabel="Initial learning rate",
           title="Matched hyperparameter validation")
    fig.colorbar(chart, ax=ax, label="Mean seconds saved vs. fixed")
    fig.savefig(figures / "hyperparameter_grid.png", dpi=165, facecolor="white")
    plt.close(fig)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
