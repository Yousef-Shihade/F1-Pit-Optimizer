"""Train, verify, select and evaluate tabular pit-strategy agents."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib
import numpy as np
import pandas as pd

from q_learning import Encoder, ModelInitializer, QAgent
from benchmark_baselines import run_validation, rollout, verify_exact_planner
from race_env import RaceEnv, make_scenario
from race_model import DEFAULT_MODEL, RaceModel
from scenario_protocol import FAMILIES, PROTOCOL_VERSION, scenario_case, scenario_cohort
from strategies import (FixedSchedule, RollingPlanner, advance,
                        deterministic_costs, fit_prior, initial_state)

matplotlib.use("Agg")
import matplotlib.pyplot as plt


STAGE = Path(__file__).resolve().parent
SEEDS = (17, 29, 43)
EPISODES = 6000
CHECKPOINTS = (1000, 3000, 6000)
VARIANTS = {"q_age": False, "q_pace": True}
LABELS = {"rolling_age": "Rolling age", "rolling_pace": "Rolling pace",
          "q_age": "Q-learning age", "q_pace": "Q-learning pace"}
COLORS = {"rolling_age": "#a9bbc6", "rolling_pace": "#608eaf",
          "q_age": "#bc7641", "q_pace": "#214b61"}


def train_episode(env: RaceEnv, agent: QAgent, scenario, rng: np.random.Generator,
                  epsilon: float) -> tuple[float, float, int]:
    observation, info = env.reset(options={"scenario": scenario})
    key = agent.encoder.key(observation)
    legal = agent.legal(info["action_mask"])
    state = initial_state()
    errors, elapsed, stops = 0.0, 0.0, 0
    shaped_total = 0.0
    while legal:
        action = agent.explore(key, legal, epsilon, rng)
        observation, reward, terminated, truncated, info = env.step(action)
        if truncated:
            raise AssertionError("Race was truncated.")
        next_key = None if terminated else agent.encoder.key(observation)
        next_legal = agent.legal(info["action_mask"])
        adjusted = (reward + 100.0 if agent.initializer is None else
                    agent.initializer.shaped_reward(state, key[7], reward, action))
        errors += abs(agent.update(key, action, adjusted, next_key, next_legal))
        shaped_total += adjusted
        elapsed -= reward
        stops += int(action != 0)
        state = advance(state, action)
        key, legal = next_key, next_legal
    if not terminated or state.lap != env.model.race_laps:
        raise AssertionError("Episode did not finish legally.")
    if abs(elapsed - info["elapsed_seconds"]) > 1e-8:
        raise AssertionError("Episode accounting mismatch.")
    if agent.initializer is not None:
        init = agent.initializer
        reference = sum(init.reference[lap] * init.multipliers[phase]
                        for lap, phase in enumerate(scenario.phases))
        expected = (-elapsed + reference + env.model.start_penalty
                    - sum(init.reference_expected) + init.planner.value(initial_state()))
        if abs(shaped_total - expected) > 1e-7:
            raise AssertionError("Reward transformation failed to telescope.")
    return elapsed, errors / env.model.race_laps, stops


def verify_q_learning(model: RaceModel) -> dict:
    """Learn a short deterministic race from a zero-initialized exact table."""
    oracle = verify_exact_planner(model)
    small = replace(model, race_laps=6)
    scenario = make_scenario(small, np.random.default_rng(0),
                             ((3, 3, "SC"), (5, 5, "VSC")), stochastic=False)
    env = RaceEnv(small)
    agent = QAgent(Encoder(False, age_width=1), learning_rate=0.30)
    rng = np.random.default_rng(2026)
    episodes = 12000
    for episode in range(episodes):
        epsilon = max(0.08, 0.50 * (1 - episode / episodes))
        train_episode(env, agent, scenario, rng, epsilon)
    learned = rollout(env, agent, scenario)
    optimum = oracle["dp_seconds"]
    if abs(learned["seconds"] - optimum) > 1e-8:
        raise AssertionError(f"Short-race Q policy: {learned['seconds']} vs {optimum}")
    return {"episodes": episodes, "states": len(agent.values), "seed": 2026,
            "q_seconds": learned["seconds"], "dp_seconds": optimum,
            "actions": learned["actions"], "gap_seconds": learned["seconds"] - optimum}


class EvaluatedPolicy:
    def __init__(self, agent: QAgent) -> None:
        self.agent = agent
        self.unseen = 0
        self.unvisited_action = 0
        self.decisions = 0

    def choose(self, observation: dict, action_mask: np.ndarray) -> int:
        key = self.agent.encoder.key(observation)
        action = self.agent.choose(observation, action_mask)
        self.decisions += 1
        visits = self.agent.visits.get(key)
        if visits is None:
            self.unseen += 1
        if visits is None or visits[action] == 0:
            self.unvisited_action += 1
        return action


def evaluate(model: RaceModel, agent: QAgent, cohort: list) -> pd.DataFrame:
    env = RaceEnv(model, include_pace=agent.encoder.include_pace)
    records = []
    for case in cohort:
        policy = EvaluatedPolicy(agent)
        result = rollout(env, policy, case.scenario)
        pit_laps = [lap for lap, action in enumerate(result["actions"], 1) if action]
        records.append({"family": case.family, "seed": case.seed,
                        "seconds": result["seconds"], "stops": len(pit_laps),
                        "first_stop_lap": pit_laps[0], "unseen": policy.unseen,
                        "unvisited_action": policy.unvisited_action,
                        "decisions": policy.decisions})
    return pd.DataFrame(records)


def fixed_trajectory(fixed: FixedSchedule) -> tuple[np.ndarray, ...]:
    state = initial_state()
    compounds, ages = [], []
    for action in fixed.actions:
        compounds.append(state.compound)
        ages.append(state.age)
        state = advance(state, action)
    return (np.arange(len(ages)), np.array(compounds), np.array(ages),
            np.asarray(fixed.actions) != 0)


def fixed_time(model: RaceModel, scenario, trajectory: tuple) -> float:
    laps, compounds, ages, stops = trajectory
    costs = deterministic_costs(model, scenario)
    return float((costs.base[laps, compounds]
                  + costs.wear[laps, compounds] * ages).sum() + costs.pit[stops].sum())


def train_run(model: RaceModel, initializer: ModelInitializer, fixed: FixedSchedule,
              variant: str, seed: int, run_index: int, cohort: list,
              fixed_seconds: pd.Series, output: Path, episodes: int,
              checkpoints: tuple[int, ...], learning_rate: float = 0.10,
              age_width: int = 3,
              schedule_episodes: int = EPISODES,
              initial_epsilon: float = 0.25) -> tuple[list[dict], list[dict]]:
    agent = QAgent(Encoder(VARIANTS[variant], age_width), initializer,
                   learning_rate)
    env = RaceEnv(model, include_pace=VARIANTS[variant])
    rng = np.random.default_rng(seed)
    history, scores = [], []
    trajectory = fixed_trajectory(fixed)
    for episode in range(1, episodes + 1):
        family = FAMILIES[(episode - 1) % len(FAMILIES)]
        replicate = 1000 + 10000 * run_index + (episode - 1) // len(FAMILIES)
        case = scenario_case(model, "train", family, replicate)
        decay = max(0.0, 1 - episode / (0.8 * schedule_episodes))
        epsilon = 0.03 + (initial_epsilon - 0.03) * decay
        seconds, td_error, stops = train_episode(
            env, agent, case.scenario, rng, epsilon,
        )
        history.append({
            "variant": variant, "training_seed": seed, "episode": episode,
            "family": family, "epsilon": epsilon, "seconds": seconds,
            "saved_seconds": fixed_time(model, case.scenario, trajectory) - seconds,
            "mean_abs_td_error": td_error, "stops": stops,
            "states": len(agent.values),
        })
        if episode in checkpoints:
            result = evaluate(model, agent, cohort)
            gains = (fixed_seconds.loc[result["seed"]].to_numpy()
                     - result["seconds"].to_numpy())
            scores.append({
                "variant": variant, "training_seed": seed, "episode": episode,
                "mean_saved_seconds": float(gains.mean()),
                "states": len(agent.values),
                "unseen_fraction": float(result.unseen.sum() / result.decisions.sum()),
            })
            agent.save(output / f"{variant}_{seed}_{episode}.npz")
            print(f"{variant} seed={seed} episode={episode}: "
                  f"validation gain={gains.mean():+.3f}s, "
                  f"states={len(agent.values):,}", flush=True)
    return history, scores


def select_checkpoints(scores: pd.DataFrame) -> dict[str, int]:
    trained = scores.loc[scores.episode.gt(0)]
    averages = trained.groupby(["variant", "episode"])["mean_saved_seconds"].mean()
    return {variant: int(averages.loc[variant].idxmax()) for variant in VARIANTS}


def evaluate_initialization(model: RaceModel, initializer: ModelInitializer,
                            cohort: list, fixed_seconds: pd.Series,
                            age_width: int = 3) -> pd.DataFrame:
    """Evaluate the untrained prior separately from checkpoint selection."""
    results = []
    for variant, include_pace in VARIANTS.items():
        initial_agent = QAgent(Encoder(include_pace, age_width), initializer)
        result = evaluate(model, initial_agent, cohort)
        result["variant"] = variant
        result["saved_seconds"] = (
            fixed_seconds.loc[result.seed].to_numpy() - result.seconds.to_numpy()
        )
        results.append(result)
    return pd.concat(results, ignore_index=True)


def summarize(baselines: pd.DataFrame, learned: pd.DataFrame) -> dict:
    rng = np.random.default_rng(404)
    summaries = {}
    for family in FAMILIES:
        base = baselines.loc[baselines.family.eq(family)].pivot(
            index="seed", columns="strategy", values="seconds")
        rows = learned.loc[learned.family.eq(family)]
        result = {}
        for variant in VARIANTS:
            variants = rows.loc[rows.variant.eq(variant)]
            pair = variants.pivot(
                index="seed", columns="training_seed", values="seconds",
            )
            average = pair.mean(axis=1)
            comparisons = {}
            for baseline in ("fixed", "rolling_age", "rolling_pace"):
                differences = base[baseline] - average
                bootstrap = rng.choice(
                    differences.to_numpy(), size=(3000, len(differences)),
                )
                ci = np.quantile(bootstrap.mean(axis=1), [0.025, 0.975])
                comparisons[baseline] = {
                    "mean_saved_seconds": float(differences.mean()),
                    "bootstrap_95_ci": ci.tolist(),
                    "win_fraction": float((differences > 1e-8).mean()),
                }
            result[variant] = {
                "mean_seconds": float(average.mean()),
                "mean_stops": float(variants.stops.mean()),
                "unseen_state_fraction": float(
                    variants.unseen.sum() / variants.decisions.sum(),
                ),
                "unvisited_action_fraction": float(
                    variants.unvisited_action.sum() / variants.decisions.sum(),
                ),
                "seed_gains_vs_fixed": {
                    str(seed): float((base.fixed - pair[seed]).mean())
                    for seed in pair.columns
                },
                "comparisons": comparisons,
            }
        pairs = rows.pivot(index=["seed", "training_seed"], columns="variant",
                           values="seconds")
        result["pace_minus_age_savings"] = float((pairs.q_age - pairs.q_pace).mean())
        summaries[family] = result
    return summaries


def plots(history: pd.DataFrame, scores: pd.DataFrame, summary: dict,
          baselines: pd.DataFrame, learned: pd.DataFrame, selected: dict,
          figures: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    for variant in VARIANTS:
        rows = history.loc[history.variant.eq(variant)]
        smoothed = rows.pivot(
            index="episode", columns="training_seed", values="saved_seconds",
        ).rolling(300, min_periods=300).mean()
        axes[0].plot(smoothed.index, smoothed.mean(axis=1),
                     color=COLORS[variant], label=LABELS[variant])
        axes[0].fill_between(
            smoothed.index, smoothed.min(axis=1), smoothed.max(axis=1),
            color=COLORS[variant], alpha=0.15,
        )
        validation = scores.loc[scores.variant.eq(variant)].pivot(
            index="episode", columns="training_seed", values="mean_saved_seconds",
        )
        axes[1].plot(validation.index, validation.mean(axis=1), marker="o",
                     color=COLORS[variant], label=LABELS[variant])
        axes[1].fill_between(
            validation.index, validation.min(axis=1), validation.max(axis=1),
            color=COLORS[variant], alpha=0.15,
        )
        axes[1].scatter(
            selected[variant], validation.loc[selected[variant]].mean(),
            s=110, facecolors="none", edgecolors=COLORS[variant], linewidths=2,
            zorder=4,
        )
    axes[0].set(title="A. Exploration during training", xlabel="Training episode",
                ylabel="Seconds saved vs. fixed (300-race mean)")
    axes[1].set(title="B. Greedy policy on validation races", xlabel="Training episode",
                ylabel="Mean seconds saved vs. fixed")
    for ax in axes:
        ax.axhline(0, color="#555555", linewidth=1)
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.legend(frameon=False)
    fig.suptitle("Q-learning progression | mean and range across three training seeds",
                 fontweight="bold")
    fig.savefig(figures / "learning_curves.png", dpi=165, facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.9), layout="constrained")
    strategies = list(LABELS)
    names = ["Predictable wear", "Fast wear", "Safety car"]
    rng = np.random.default_rng(404)
    for i, strategy in enumerate(strategies):
        gains, intervals, counts = [], [], []
        for family in FAMILIES:
            family_baselines = baselines.loc[baselines.family.eq(family)]
            base = family_baselines.pivot(
                index="seed", columns="strategy", values="seconds",
            )
            if strategy in VARIANTS:
                comparison = summary[family][strategy]["comparisons"]["fixed"]
                gains.append(comparison["mean_saved_seconds"])
                intervals.append(comparison["bootstrap_95_ci"])
                counts.append(summary[family][strategy]["mean_stops"])
            else:
                differences = (base.fixed - base[strategy]).to_numpy()
                gains.append(float(differences.mean()))
                bootstrap = rng.choice(differences, size=(3000, len(differences)))
                intervals.append(np.quantile(bootstrap.mean(axis=1), [0.025, 0.975]))
                counts.append(float(family_baselines.loc[
                    family_baselines.strategy.eq(strategy), "stops",
                ].mean()))
        positions = np.arange(3) + (i - 1.5) * 0.19
        axes[0].bar(positions, gains, width=0.18, color=COLORS[strategy],
                    label=LABELS[strategy], yerr=np.abs(np.asarray(intervals).T - gains),
                    capsize=3, error_kw={"linewidth": 1})
        axes[1].bar(positions, counts, width=0.18, color=COLORS[strategy])
    axes[0].axhline(0, color="#555555", linewidth=1)
    axes[1].axhline(1, color="#555555", linestyle="--", linewidth=1)
    axes[0].set(title="A. Mean savings with 95% bootstrap CI", ylabel="Seconds saved vs. fixed")
    axes[1].set(title="B. Mean number of stops", ylabel="Pit stops per race")
    for ax in axes:
        ax.set_xticks(np.arange(3), names)
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Paired validation | learned and model-based strategies", fontweight="bold")
    fig.savefig(figures / "validation_comparison.png", dpi=165, facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), sharey=True,
                            layout="constrained")
    for ax, family, name in zip(axes, FAMILIES, names):
        for variant in VARIANTS:
            rows = learned.loc[learned.family.eq(family) & learned.variant.eq(variant)]
            ax.hist(rows.first_stop_lap, bins=np.arange(0.5, 64.0, 3), density=True,
                    histtype="step", linewidth=2, color=COLORS[variant], label=LABELS[variant])
        ax.axvline(28, color="#555555", linestyle="--", label="Fixed stop (lap 28)")
        ax.set(title=name, xlabel="First pit-stop lap")
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("Density")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Pit timing across validation races and training seeds", fontweight="bold")
    fig.savefig(figures / "pit_timing.png", dpi=165, facecolor="white")
    plt.close(fig)


def finalize_results(model: RaceModel, initializer: ModelInitializer, cohort: list,
                     baselines: pd.DataFrame, fixed_seconds: pd.Series,
                     history: pd.DataFrame, scores: pd.DataFrame,
                     verification: dict, args: argparse.Namespace) -> None:
    initial = evaluate_initialization(model, initializer, cohort, fixed_seconds,
                                      args.age_width)
    initial_scores = [
        {"variant": variant, "training_seed": seed, "episode": 0,
         "mean_saved_seconds": float(initial.loc[
             initial.variant.eq(variant), "saved_seconds",
         ].mean()),
         "states": 0, "unseen_fraction": 1.0}
        for variant in VARIANTS for seed in SEEDS
    ]
    scores = pd.concat([pd.DataFrame(initial_scores), scores], ignore_index=True)
    selected = select_checkpoints(scores)
    results = []
    matched_results = []
    matched_policies = {}
    policy_dir = args.artifacts_dir / "policies"
    policy_dir.mkdir(exist_ok=True)
    for variant, episode in selected.items():
        for seed in SEEDS:
            path = policy_dir / f"{variant}_{seed}.npz"
            shutil.copyfile(args.output_dir / f"{variant}_{seed}_{episode}.npz", path)
            agent = QAgent.load(path, initializer)
            result = evaluate(model, agent, cohort)
            gain = float((fixed_seconds.loc[result.seed].to_numpy()
                          - result.seconds.to_numpy()).mean())
            checkpoint = scores.loc[
                scores.variant.eq(variant) & scores.training_seed.eq(seed)
                & scores.episode.eq(episode), "mean_saved_seconds",
            ]
            expected = checkpoint.iloc[0]
            if abs(gain - expected) > 1e-9:
                raise AssertionError("Reloaded policy differs from checkpoint evaluation.")
            selected_result = result.assign(variant=variant, training_seed=seed,
                                            checkpoint=episode)
            results.append(selected_result)
            if episode == EPISODES:
                matched_results.append(selected_result)
                matched_path = path
            else:
                matched_path = args.artifacts_dir / "matched_budget" / path.name
                matched_path.parent.mkdir(exist_ok=True)
                shutil.copyfile(
                    args.output_dir / f"{variant}_{seed}_{EPISODES}.npz", matched_path,
                )
                matched_agent = QAgent.load(matched_path, initializer)
                matched = evaluate(model, matched_agent, cohort)
                matched_results.append(matched.assign(
                    variant=variant, training_seed=seed, checkpoint=EPISODES,
                ))
            matched_policies[path.name] = {
                "path": matched_path.relative_to(args.artifacts_dir).as_posix(),
                "sha256": hashlib.sha256(matched_path.read_bytes()).hexdigest(),
            }
    learned = pd.concat(results, ignore_index=True)
    matched = pd.concat(matched_results, ignore_index=True)
    summary = summarize(baselines, learned)
    initial_summary = {}
    for family in FAMILIES:
        initial_summary[family] = {}
        for variant in VARIANTS:
            gain = float(initial.loc[
                initial.family.eq(family) & initial.variant.eq(variant),
                "saved_seconds",
            ].mean())
            comparison = summary[family][variant]["comparisons"]["fixed"]
            selected_gain = comparison["mean_saved_seconds"]
            initial_summary[family][variant] = {
                "initial_gain_vs_fixed": gain,
                "improvement_after_training": selected_gain - gain,
            }
    report = {"protocol_version": PROTOCOL_VERSION,
              "model_sha256": hashlib.sha256(DEFAULT_MODEL.read_bytes()).hexdigest(),
              "learning_rate": args.learning_rate, "age_width": args.age_width,
              "training_seeds": list(SEEDS), "training_episodes_per_run": EPISODES,
              "checkpoints": list(CHECKPOINTS), "selected_checkpoints": selected,
              "validation_per_family": 64, "short_race_verification": verification,
              "checkpoint_scores": scores.to_dict("records"), "validation_results": summary,
              "matched_budget_validation_results": summarize(baselines, matched),
              "matched_budget_policies": matched_policies,
              "initialization_comparison": initial_summary,
              "policy_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                for path in sorted(policy_dir.glob("*.npz"))}}
    history.to_csv(args.output_dir / "training_history.csv", index=False)
    learned.to_csv(args.output_dir / "validation_races.csv", index=False)
    matched.to_csv(args.output_dir / "matched_budget_validation_races.csv", index=False)
    baselines.to_csv(args.output_dir / "validation_baselines.csv", index=False)
    scores.to_csv(args.artifacts_dir / "checkpoint_scores.csv", index=False)
    (args.artifacts_dir / "training_summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    plots(history, scores, summary, baselines, learned, selected, args.figures_dir)
    print(json.dumps({"selected_checkpoints": selected, "validation_results": summary,
                      "initialization_comparison": initial_summary}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=STAGE / "output")
    parser.add_argument("--artifacts-dir", type=Path, default=STAGE / "artifacts")
    parser.add_argument("--figures-dir", type=Path, default=STAGE / "figures")
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--age-width", type=int)
    args = parser.parse_args()
    tuning_path = args.artifacts_dir / "tuning_summary.json"
    if tuning_path.exists():
        tuning = json.loads(tuning_path.read_text(encoding="utf-8"))
        model_hash = hashlib.sha256(DEFAULT_MODEL.read_bytes()).hexdigest()
        if (tuning["model_sha256"] != model_hash
                or tuning["protocol_version"] != PROTOCOL_VERSION):
            parser.error("Tuning artifact does not match the current model or "
                         "scenario protocol.")
        if args.learning_rate is None:
            args.learning_rate = tuning["selected_learning_rate"]
        if args.age_width is None:
            args.age_width = tuning["selected_age_width"]
    if args.learning_rate is None:
        args.learning_rate = 0.10
    if args.age_width is None:
        args.age_width = 3
    if not 0 < args.learning_rate <= 1 or args.age_width < 1:
        parser.error("Learning rate must be in (0, 1] and age width positive.")
    for directory in (args.output_dir, args.artifacts_dir, args.figures_dir):
        directory.mkdir(parents=True, exist_ok=True)
    model = RaceModel.load()
    verification = verify_q_learning(model)
    print(f"Cold-start verification passed: {verification}", flush=True)
    prior = fit_prior(model, scenario_cohort(model, "train", 128))
    initializer = ModelInitializer(model, prior)
    fixed = FixedSchedule(initializer.planner.schedule(initial_state()))
    baselines, _ = run_validation(model, fixed, RollingPlanner(model, prior))
    fixed_seconds = baselines.loc[baselines.strategy.eq("fixed")].set_index("seed").seconds
    cohort = scenario_cohort(model, "validation", 64)
    trajectories, evaluations = [], []
    for index, seed in enumerate(SEEDS):
        for variant in VARIANTS:
            logs, scores = train_run(model, initializer, fixed, variant, seed, index,
                                     cohort, fixed_seconds, args.output_dir, EPISODES,
                                     CHECKPOINTS, args.learning_rate, args.age_width)
            trajectories.extend(logs)
            evaluations.extend(scores)
    finalize_results(model, initializer, cohort, baselines, fixed_seconds,
                     pd.DataFrame(trajectories), pd.DataFrame(evaluations),
                     verification, args)


if __name__ == "__main__":
    main()
