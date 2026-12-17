"""Post-hoc validation sensitivity to the initial exploration probability."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json

from train_agents import (
    CHECKPOINTS, EPISODES, SEEDS, STAGE, VARIANTS, FixedSchedule,
    ModelInitializer, RaceModel, RaceEnv, fit_prior, initial_state, plt,
    pd, rollout, scenario_cohort, train_run,
)


def run_setting(setting):
    epsilon, index = setting
    model = RaceModel.load()
    prior = fit_prior(model, scenario_cohort(model, "train", 128))
    initializer = ModelInitializer(model, prior)
    fixed = FixedSchedule(initializer.planner.schedule(initial_state()))
    cohort = scenario_cohort(model, "validation", 64)
    env = RaceEnv(model)
    times = pd.Series({
        case.seed: rollout(env, fixed, case.scenario)["seconds"] for case in cohort
    })
    report = json.loads((STAGE / "artifacts/training_summary.json").read_text())
    directory = STAGE / "output/exploration" / str(epsilon)
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    for variant in VARIANTS:
        _, scores = train_run(
            model, initializer, fixed, variant, SEEDS[index], index, cohort,
            times, directory, EPISODES, CHECKPOINTS,
            report["learning_rate"], report["age_width"], initial_epsilon=epsilon,
        )
        records.extend(dict(score, initial_epsilon=epsilon) for score in scores)
    return records


def main():
    settings = product((0.10, 0.40), range(len(SEEDS)))
    with ProcessPoolExecutor(max_workers=3) as pool:
        trials = [row for run in pool.map(run_setting, settings) for row in run]
    original = pd.read_csv(STAGE / "artifacts/checkpoint_scores.csv")
    original = original.loc[original.episode.gt(0)].assign(initial_epsilon=0.25)
    scores = pd.concat([original, pd.DataFrame(trials)], ignore_index=True)
    scores.to_csv(STAGE / "artifacts/exploration.csv", index=False)
    final = scores.loc[scores.episode.eq(EPISODES)]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for ax, field, title in zip(
        axes, ["mean_saved_seconds", "unseen_fraction"],
        ["Seconds saved against fixed", "Unseen decisions (%)"],
    ):
        for variant, color in zip(VARIANTS, ["#ba642e", "#168778"]):
            data = final.loc[final.variant.eq(variant)]
            matrix = data.pivot(index="initial_epsilon", columns="training_seed",
                                values=field)
            if field == "unseen_fraction":
                matrix *= 100
            ax.plot(matrix.index, matrix.mean(axis=1), "o-", color=color,
                    label=variant.replace("_", " ").title())
            ax.scatter(data.initial_epsilon, data[field] * (100 if field == "unseen_fraction" else 1),
                       color=color, alpha=0.45)
        ax.set(title=title, xlabel="Initial exploration probability",
               xticks=[0.1, 0.25, 0.4])
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].axhline(0, color="gray", linestyle="--")
    axes[1].legend(frameon=False)
    fig.suptitle("Validation at 6,000 episodes · three training seeds", weight="bold")
    fig.savefig(STAGE / "figures/exploration.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
