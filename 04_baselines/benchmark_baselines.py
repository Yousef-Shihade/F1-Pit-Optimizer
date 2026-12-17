"""Develop and validate fixed and rolling strategies on paired race cases."""

import argparse
from dataclasses import replace
import hashlib
from itertools import product
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from strategies import (
    ExactPlanner, FixedSchedule, RollingPlanner, deterministic_costs,
    fit_prior, initial_state,
)
from race_env import RaceEnv, make_scenario
from race_model import COMPOUNDS, DEFAULT_MODEL, PHASES, RaceModel
from scenario_protocol import (
    FAMILIES, PROTOCOL_VERSION, scenario_cohort,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt


STAGE = Path(__file__).resolve().parent
DEVELOPMENT_PER_FAMILY = 128
VALIDATION_PER_FAMILY = 64


def rollout(env: RaceEnv, policy, scenario) -> dict:
    """Evaluate a policy using only the observation and legal-action mask."""
    observation, info = env.reset(options={
        "scenario": scenario, "starting_compound": "MEDIUM",
    })
    lap_times, actions = [], []
    for lap in range(env.model.race_laps):
        action = policy.choose(observation, info["action_mask"])
        if not info["action_mask"][action]:
            raise AssertionError("Policy produced an infeasible action.")
        observation, reward, terminated, truncated, info = env.step(action)
        actions.append(action)
        lap_times.append(float(-reward))
        if truncated or terminated != (lap == env.model.race_laps - 1):
            raise AssertionError("Unexpected race termination.")
    elapsed = float(sum(lap_times))
    if not np.isclose(elapsed, info["elapsed_seconds"]):
        raise AssertionError("Race reward and elapsed time disagree.")
    if observation["compounds_used"].sum() < 2:
        raise AssertionError("Strategy did not satisfy the dry-tire rule.")
    return {"seconds": elapsed, "actions": actions, "lap_times": lap_times}


def stops(actions: list[int] | tuple[int, ...]) -> list[dict]:
    return [
        {"lap": lap, "compound": COMPOUNDS[action - 1]}
        for lap, action in enumerate(actions, 1) if action != 0
    ]


def verify_exact_planner(model: RaceModel) -> dict:
    """Compare against independent enumeration, then replay a full oracle."""
    small_model = replace(model, race_laps=6)
    small_scenario = make_scenario(
        small_model, np.random.default_rng(0),
        phase_windows=((3, 3, "SC"), (5, 5, "VSC")), stochastic=False,
    )
    small_env = RaceEnv(small_model)
    enumeration_best = float("inf")
    legal_schedules = 0
    for candidate in product(range(4), repeat=small_model.race_laps):
        _, info = small_env.reset(options={"scenario": small_scenario})
        for action in candidate:
            if not info["action_mask"][action]:
                break
            _, _, terminated, _, info = small_env.step(action)
        else:
            if not terminated:
                raise AssertionError("Enumeration did not finish.")
            legal_schedules += 1
            enumeration_best = min(enumeration_best, info["elapsed_seconds"])

    small_dp = ExactPlanner(deterministic_costs(small_model, small_scenario))
    small_value = small_dp.value(initial_state())
    if not np.isclose(enumeration_best, small_value, atol=1e-8, rtol=0):
        raise AssertionError("Dynamic programming disagrees with enumeration.")

    full_scenario = make_scenario(
        model, np.random.default_rng(0),
        phase_windows=((20, 22, "SC"), (43, 44, "VSC")), stochastic=False,
    )
    full_dp = ExactPlanner(deterministic_costs(model, full_scenario))
    full_value = full_dp.value(initial_state())
    actions = full_dp.schedule(initial_state())
    result = rollout(RaceEnv(model), FixedSchedule(actions), full_scenario)
    if not np.isclose(full_value, result["seconds"], atol=1e-8, rtol=0):
        raise AssertionError("Oracle schedule and environment disagree.")
    return {
        "small_race_laps": small_model.race_laps,
        "legal_schedules_enumerated": legal_schedules,
        "enumeration_seconds": enumeration_best,
        "dp_seconds": small_value,
        "full_race_laps": model.race_laps,
        "known_phase_windows": [[20, 22, "SC"], [43, 44, "VSC"]],
        "full_dp_seconds": full_value,
        "full_environment_seconds": result["seconds"],
        "full_optimal_stops": stops(actions),
    }


def run_validation(model: RaceModel, fixed: FixedSchedule,
                   rolling: RollingPlanner) -> tuple[pd.DataFrame, dict]:
    cohort = scenario_cohort(model, "validation", VALIDATION_PER_FAMILY)
    env_age = RaceEnv(model, include_pace=False)
    env_pace = RaceEnv(model, include_pace=True)
    rows = []
    example = None
    first_fixed_stop = next(i for i, action in enumerate(fixed.actions, 1)
                            if action)
    for case in cohort:
        results = {
            "fixed": rollout(env_age, fixed, case.scenario),
            "rolling_age": rollout(env_age, rolling, case.scenario),
            "rolling_pace": rollout(env_pace, rolling, case.scenario),
        }
        for strategy, result in results.items():
            rows.append({
                "family": case.family, "seed": case.seed,
                "strategy": strategy, "seconds": result["seconds"],
                "stops": sum(action != 0 for action in result["actions"]),
            })
        # Select the first SC beginning near the planned stop by conditions
        # alone, independently of the strategies' observed performance.
        sc_laps = np.flatnonzero(case.scenario.phases == PHASES.index("SC")) + 1
        if (case.family == "safety_car" and example is None and len(sc_laps)
                and first_fixed_stop - 10 <= sc_laps[0] <= first_fixed_stop):
            example = {
                "seed": case.seed, "phases": case.scenario.phases.tolist(),
                "strategies": results,
            }
    if example is None:
        raise AssertionError("Expected an SC near the scheduled stop.")
    return pd.DataFrame(rows), example


def summarize(results: pd.DataFrame) -> dict:
    """Compute paired savings and empirical bootstrap intervals."""
    rng = np.random.default_rng(404)
    summary = {}
    for family in FAMILIES:
        rows = results.loc[results["family"].eq(family)]
        paired = rows.pivot(index="seed", columns="strategy", values="seconds")
        estimates = {}
        for strategy in ("rolling_age", "rolling_pace"):
            savings = (paired["fixed"] - paired[strategy]).to_numpy()
            sample = rng.choice(savings, size=(3000, len(savings)), replace=True)
            lo, hi = np.quantile(sample.mean(axis=1), [0.025, 0.975])
            estimates[strategy] = {
                "mean_saved_seconds": float(savings.mean()),
                "median_saved_seconds": float(np.median(savings)),
                "bootstrap_95_ci": [float(lo), float(hi)],
                "win_fraction": float((savings > 1e-8).mean()),
            }
        summary[family] = {
            "paired_races": len(paired),
            "mean_seconds": paired.mean().to_dict(),
            "mean_stops": rows.groupby("strategy")["stops"].mean().to_dict(),
            "relative_to_fixed": estimates,
            "pace_minus_age_savings": float(
                (paired["rolling_age"] - paired["rolling_pace"]).mean()
            ),
        }
    return summary


def plot_comparison(summary: dict, results: pd.DataFrame,
                    figures: Path) -> None:
    colors = {"rolling_age": "#608eaf", "rolling_pace": "#264762"}
    labels = {"rolling_age": "Rolling: age", "rolling_pace": "Rolling: pace"}
    names = ["Predictable wear", "Fast wear", "Safety car"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for j, strategy in enumerate(colors):
        positions = np.arange(len(FAMILIES)) + (j - 0.5) * 0.32
        values = [summary[f]["relative_to_fixed"][strategy] for f in FAMILIES]
        means = np.array([v["mean_saved_seconds"] for v in values])
        bounds = np.array([v["bootstrap_95_ci"] for v in values])
        axes[0].bar(
            positions, means, width=0.30, label=labels[strategy],
            color=colors[strategy], yerr=np.abs(bounds.T - means),
            capsize=4,
        )
    axes[0].set_xticks(np.arange(len(FAMILIES)), names)
    axes[0].axhline(0, linewidth=1, color="#333333")
    axes[0].set(title="A. Paired gain vs. fixed schedule",
                ylabel="Mean seconds saved (95% bootstrap CI)")
    axes[0].legend(frameon=False)

    samples = []
    for family in FAMILIES:
        rows = results.loc[results["family"].eq(family)]
        paired = rows.pivot(index="seed", columns="strategy", values="seconds")
        samples.append((paired["fixed"] - paired["rolling_pace"]).to_numpy())
    axes[1].boxplot(samples, tick_labels=names, patch_artist=True,
                   boxprops={"facecolor": "#c7dce8"},
                   medianprops={"color": "#264762", "linewidth": 2})
    axes[1].axhline(0, linewidth=1, color="#333333", linestyle="--")
    axes[1].set(title="B. Rolling pace savings distribution",
                ylabel="Seconds saved per race")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    fig.suptitle("Synthetic validation | paired strategy benchmarks",
                 fontweight="bold", fontsize=16)
    fig.savefig(figures / "baseline_comparison.png", dpi=165, facecolor="white")
    plt.close(fig)


def plot_example(example: dict, figures: Path) -> None:
    phases = example["phases"]
    laps = np.arange(1, len(phases) + 1)
    strategies = example["strategies"]
    colors = {"fixed": "#9a6331", "rolling_age": "#608eaf",
              "rolling_pace": "#264762"}
    labels = {"fixed": "Fixed schedule", "rolling_age": "Rolling: age",
              "rolling_pace": "Rolling: pace"}
    tyre_colors = {"SOFT": "#b83936", "MEDIUM": "#a46b13", "HARD": "#526378"}
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True,
                            layout="constrained")

    for index, (strategy, result) in enumerate(strategies.items()):
        current, start = "MEDIUM", 1
        for stop in stops(result["actions"]):
            lap = stop["lap"]
            axes[0].barh(index, lap - start + 1, left=start - 0.5,
                         height=0.44, color=tyre_colors[current])
            start, current = lap + 1, stop["compound"]
        axes[0].barh(index, len(laps) - start + 1, left=start - 0.5,
                     height=0.44, color=tyre_colors[current])
        if strategy != "fixed":
            gain = np.cumsum(
                np.asarray(strategies["fixed"]["lap_times"])
                - np.asarray(result["lap_times"])
            )
            axes[1].plot(laps, gain, label=labels[strategy],
                         color=colors[strategy], linewidth=2)
    for ax in axes:
        for lap, phase in enumerate(phases, 1):
            if phase:
                ax.axvspan(
                    lap - 0.5, lap + 0.5, zorder=0, alpha=0.6,
                    color="#ead39e" if PHASES[phase] == "SC" else "#d7e6f2",
                )
        ax.spines[["top", "right"]].set_visible(False)
    from matplotlib.patches import Patch
    legend = [Patch(color=color, label=name.title())
              for name, color in tyre_colors.items()]
    legend.extend([Patch(color="#ead39e", label="SC"),
                   Patch(color="#d7e6f2", label="VSC")])
    axes[0].legend(handles=legend, frameon=False, ncols=5, loc="upper center",
                   bbox_to_anchor=(0.5, 1.3))
    axes[0].set_yticks(range(3), [labels[s] for s in strategies])
    axes[0].invert_yaxis()
    axes[1].axhline(0, color="#333333", linestyle="--", linewidth=1)
    axes[1].legend(frameon=False)
    axes[1].set(xlabel="Race lap", ylabel="Seconds saved vs. fixed schedule")
    axes[1].grid(axis="y", alpha=0.2)
    fig.suptitle(f"Example safety-car race | validation seed {example['seed']}",
                 fontsize=15, fontweight="bold")
    fig.savefig(figures / "example_strategies.png", dpi=165, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=STAGE / "output")
    parser.add_argument("--artifacts-dir", type=Path, default=STAGE / "artifacts")
    parser.add_argument("--figures-dir", type=Path, default=STAGE / "figures")
    args = parser.parse_args()

    model = RaceModel.load()
    oracle = verify_exact_planner(model)
    print("Exact planner agrees with enumeration and full replay.", flush=True)
    development = scenario_cohort(model, "train", DEVELOPMENT_PER_FAMILY)
    prior = fit_prior(model, development)
    optimizer = ExactPlanner(prior.costs)
    fixed = FixedSchedule(optimizer.schedule(initial_state()))
    fixed_value = optimizer.value(initial_state())
    print(f"Fixed schedule: {stops(fixed.actions)}", flush=True)
    rolling = RollingPlanner(model, prior)
    results, example = run_validation(model, fixed, rolling)
    summary = summarize(results)
    report = {
        "protocol_version": PROTOCOL_VERSION,
        "model_sha256": hashlib.sha256(DEFAULT_MODEL.read_bytes()).hexdigest(),
        "development_per_family": DEVELOPMENT_PER_FAMILY,
        "validation_per_family": VALIDATION_PER_FAMILY,
        "fixed_expected_seconds_on_development": fixed_value,
        "fixed_stops": stops(fixed.actions),
        "results": summary,
        "exact_planner_check": oracle,
        "example_seed": example["seed"],
        "example_stops": {
            name: stops(result["actions"])
            for name, result in example["strategies"].items()
        },
        "example_saved_seconds": {
            name: example["strategies"]["fixed"]["seconds"] - result["seconds"]
            for name, result in example["strategies"].items()
        },
    }
    for directory in (args.output_dir, args.artifacts_dir, args.figures_dir):
        directory.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output_dir / "validation_races.csv", index=False)
    (args.artifacts_dir / "benchmark_summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    (args.artifacts_dir / "fixed_schedule.json").write_text(
        json.dumps({"actions": fixed.actions, "stops": stops(fixed.actions)},
                   indent=2) + "\n", encoding="utf-8",
    )
    plot_comparison(summary, results, args.figures_dir)
    plot_example(example, args.figures_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
