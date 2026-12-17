"""Frozen-policy evaluation on paired test scenarios and Singapore 2025."""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

STAGE = Path(__file__).resolve().parent
TRAINING = STAGE.parent / "05_rl_training"
sys.path.insert(0, str(TRAINING))

from q_learning import ModelInitializer, QAgent
from benchmark_baselines import rollout
from race_env import RaceEnv
from race_model import COMPOUNDS, DEFAULT_MODEL, RaceModel
from scenario_protocol import PROTOCOL_VERSION, scenario_cohort
from strategies import FixedSchedule, RollingPlanner, fit_prior, initial_state
import calibrate

OUTPUT = STAGE / "output"
ARTIFACTS = STAGE / "artifacts"
PER_FAMILY = 128


def verify(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Frozen input mismatch: {path}")


def policies(model):
    folder = TRAINING / "artifacts"
    report = json.loads((folder / "training_summary.json").read_text())
    verify(DEFAULT_MODEL, report["model_sha256"])
    if report["protocol_version"] != PROTOCOL_VERSION:
        raise ValueError("Scenario protocol changed")
    prior = fit_prior(model, scenario_cohort(model, "train", 128))
    initializer = ModelInitializer(model, prior)
    fixed = initializer.planner.schedule(initial_state())
    saved = STAGE.parent / "04_baselines/artifacts/fixed_schedule.json"
    if list(fixed) != json.loads(saved.read_text())["actions"]:
        raise ValueError("Fixed strategy changed")
    rolling = RollingPlanner(model, prior)
    yield "fixed", 0, FixedSchedule(fixed), False
    yield "rolling_age", 0, rolling, False
    yield "rolling_pace", 0, rolling, True
    for variant, episode in report["selected_checkpoints"].items():
        for seed in report["training_seeds"]:
            name = f"{variant}_{seed}.npz"
            path = folder / "policies" / name
            verify(path, report["policy_sha256"][name])
            agent = QAgent.load(path, initializer)
            yield variant, seed, agent, agent.encoder.include_pace
            if episode != report["training_episodes_per_run"]:
                matched = report["matched_budget_policies"][name]
                path = folder / matched["path"]
                verify(path, matched["sha256"])
                agent = QAgent.load(path, initializer)
                yield variant + "_full", seed, agent, agent.encoder.include_pace


def historical(model):
    data = calibrate.DATA_STAGE / "output/circuit_comparison"
    race = calibrate.load_race("test", data)
    laps = calibrate.annotate_laps(race)
    green = calibrate.predict_pace(laps, asdict(model))
    phase = calibrate.phase_adjusted(laps, green, model.phase_multipliers)
    offsets, available, median = calibrate.causal_offsets(laps, green)
    later = laps.clean_pace & available
    pairs = calibrate.pit_samples(race, laps, phase)
    replay = calibrate.validation_replay(laps, phase, model, pairs)
    totals = replay.groupby("driver_number")[
        ["lap_duration", "raw_prediction", "causal_prediction"]
    ].sum()
    totals.to_csv(OUTPUT / "replay.csv")
    results = {
        label: calibrate.metrics(laps.lap_duration[later], prediction[later])
        for label, prediction in [
            ("zero_shot", green), ("median", median), ("adjusted", green + offsets)
        ]
    }
    for column in ("raw_prediction", "causal_prediction"):
        results[column] = calibrate.metrics(totals.lap_duration, totals[column])
    (ARTIFACTS / "historical.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(results, flush=True)


def conditions(model, case):
    yield "nominal", model, case.scenario
    if case.family != "safety_car":
        return
    for delta in (-8, 8):
        losses = dict(model.pit_losses)
        losses["SC"] += delta
        yield f"SC {delta:+d} s", replace(model, pit_losses=losses), case.scenario
    # Shift latent wear so the policy's nominal pace reference stays frozen.
    wear = case.scenario.wear_deltas.copy()
    wear[COMPOUNDS.index("SOFT")] += 0.5 * model.wear_rates["SOFT"]
    yield "Soft +50%", model, replace(case.scenario, wear_deltas=wear)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--simulation-only", action="store_true",
        help="Run frozen-policy experiments without local OpenF1 snapshots.",
    )
    args = parser.parse_args()
    for folder in (OUTPUT, ARTIFACTS):
        folder.mkdir(exist_ok=True)
    model = RaceModel.load()
    agents = list(policies(model))
    if not args.simulation_only:
        historical(model)
    rows = []
    for index, case in enumerate(scenario_cohort(model, "test", PER_FAMILY)):
        if index % PER_FAMILY == 0:
            print(case.family, flush=True)
        for condition, world, scenario in conditions(model, case):
            environments = {pace: RaceEnv(world, pace) for pace in (False, True)}
            for strategy, seed, agent, pace in agents:
                result = rollout(environments[pace], agent, scenario)
                actions = result["actions"]
                rows.append({
                    "condition": condition, "family": case.family,
                    "scenario": case.seed, "strategy": strategy, "seed": seed,
                    "seconds": result["seconds"], "stops": sum(bool(a) for a in actions),
                    "first_stop": next(i for i, a in enumerate(actions, 1) if a),
                    "actions": "".join(map(str, actions)),
                    **{c: actions.count(i) for i, c in enumerate(COMPOUNDS, 1)},
                })
    frame = pd.DataFrame(rows)
    if len(frame) != 6 * PER_FAMILY * len(agents):
        raise AssertionError("Incomplete test cohort")
    frame.to_csv(OUTPUT / "races.csv", index=False)


if __name__ == "__main__":
    main()
