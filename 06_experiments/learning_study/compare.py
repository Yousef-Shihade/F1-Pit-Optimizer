"""Paired evaluation on unused simulator seeds."""
import argparse
import json

import numpy as np
import pandas as pd

from study import (HERE, OUT, SEEDS, FAMILIES, RaceModel, RaceEnv, Encoder,
                   QAgent, policies, prior_for, rollout, scenario_case)
from network import Policy
from evaluate import verify


def candidates(model, frozen):
    folder = HERE / "frozen" if frozen else OUT
    if frozen:
        hashes = json.loads((folder / "sha256.json").read_text())
    for name, seed, strategy, pace in policies(model):
        if name in ("fixed", "rolling_age", "rolling_pace", "q_age"):
            yield name, seed, strategy, pace
    yield "initial", 0, QAgent(Encoder(False), prior_for(model)), False
    for seed in SEEDS:
        for kind in ("cold", "shaped", "dqn"):
            path = folder / f"{kind}_{seed}_6000.npz"
            if frozen:
                verify(path, hashes[path.name])
            # Both zero-start tables use zero for unseen rows at inference.
            policy = Policy.load(path) if kind == "dqn" else QAgent.load(path, None)
            yield kind, seed, policy, False


def evaluate(frozen=False):
    model = RaceModel.load()
    cases = [scenario_case(model, "test", family, index)
             for family in FAMILIES for index in range(10000, 10128)]
    records = []
    for name, seed, strategy, pace in candidates(model, frozen):
        env = RaceEnv(model, include_pace=pace)
        for case in cases:
            result = rollout(env, strategy, case.scenario)
            stops = np.flatnonzero(result["actions"]) + 1
            records.append((case.family, case.seed, name, seed, result["seconds"],
                            len(stops), int(stops[0])))
    frame = pd.DataFrame(records, columns=["family", "case", "policy", "seed",
                                           "seconds", "stops", "first_stop"])
    validate(frame)
    if frozen:
        expected = pd.read_csv(HERE / "races.csv.gz")
        pd.testing.assert_frame_equal(frame, expected, rtol=0, atol=1e-8)
        print("Verified all 6,144 frozen race records.")
        return
    frame.to_csv(HERE / "races.csv.gz", index=False, compression={
        "method": "gzip", "mtime": 0})


def validate(frame):
    """Reject substituted seeds and cases even when the matrix is complete."""
    expected = {(name, 0) for name in ("fixed", "initial", "rolling_age", "rolling_pace")}
    expected.update((name, seed) for name in ("cold", "shaped", "dqn", "q_age")
                    for seed in SEEDS)
    cases = {(family, 300_000_000 + i * 1_000_000 + j)
             for i, family in enumerate(FAMILIES) for j in range(10000, 10128)}
    if (set(zip(frame.policy, frame.seed)) != expected
            or set(zip(frame.family, frame.case)) != cases
            or not frame.stops.isin(range(1, 6)).all()
            or not frame.first_stop.isin(range(1, 62)).all()
            or not (frame.seconds > 0).all()):
        raise ValueError("Unexpected policy, scenario or race outcome")
    index = ["family", "case"]
    times = frame.pivot(index=index, columns=["policy", "seed"], values="seconds")
    if times.shape != (384, 16) or not np.isfinite(times.values).all():
        raise ValueError("Incomplete pairs")
    return times


def summarize(frame):
    times = validate(frame)
    means = times.T.groupby(level=0).mean().T
    rng = np.random.default_rng(20261217)
    draws = rng.integers(128, size=(3, 10000, 128))
    rows = []
    for name in means.columns:
        refs = ["fixed"] if name != "fixed" else []
        if name == "q_age":
            refs += ["initial", "shaped", "rolling_age"]
        if name in ("dqn", "shaped"):
            refs += ["cold"]
        for ref in refs:
            diff = means[ref] - means[name]
            values = np.stack([diff.loc[f].to_numpy() for f in FAMILIES])
            boot = np.take_along_axis(values[:, None, :], draws, axis=2).mean(2)
            for family, delta, samples in zip(
                (*FAMILIES, "balanced"), [*values, values.ravel()],
                [*boot, boot.mean(0)], strict=True
            ):
                rows.append((name, ref, family, delta.mean(),
                             *np.quantile(samples, [0.025, 0.975])))
    summary = pd.DataFrame(rows, columns=["policy", "reference", "family",
                                          "saved", "low", "high"])
    summary.to_csv(HERE / "effects.csv", index=False, float_format="%.6f")
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-frozen", action="store_true")
    args = parser.parse_args()
    evaluate(args.verify_frozen)
    if not args.verify_frozen:
        summarize(pd.read_csv(HERE / "races.csv.gz"))
