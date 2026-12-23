"""Reproduce the locked comparison using frozen policies without PyTorch."""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from study import (HERE, OUT, SEEDS, FAMILIES, RaceEnv, RaceModel, policies,
                   rollout, scenario_case)
from final_train import FROZEN, RUNS, KINDS, file
from timing import ExactAge
from pace import PacePolicy
from network import Policy
from evaluate import verify

MANIFEST = FROZEN / "final_sha256.json"
DATA = HERE / "final_races.csv.gz"
N = 1024
START = 600000
COLUMNS = ["family", "case", "agent", "seed", "seconds", "actions"]


def seal():
    paths = [file(k, s) for k in KINDS for s in RUNS]
    digests = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    MANIFEST.write_text(json.dumps(digests, indent=2) + "\n")


def candidates(model, group):
    if group == 0:
        for name, seed, agent, pace in policies(model):
            if name != "q_pace_full":
                yield name, seed, agent, pace
        hashes = json.loads((FROZEN / "sha256.json").read_text())
        for seed in SEEDS:
            path = FROZEN / f"dqn_{seed}_6000.npz"
            verify(path, hashes[path.name])
            yield "plain_dqn", seed, Policy.load(path), False
    else:
        hashes = json.loads(MANIFEST.read_text())
        for seed in RUNS[group - 1::4]:
            for kind, cls in zip(KINDS, (PacePolicy, ExactAge), strict=True):
                path = file(kind, seed)
                verify(path, hashes[path.name])
                yield kind, seed, cls.load(path), True


def group_path(group):
    return OUT / f"final_group_{group}.csv"


def score(group):
    model = RaceModel.load()
    cases = [scenario_case(model, "test", f, START + i)
             for f in FAMILIES for i in range(N)]
    rows = []
    for name, seed, agent, pace in candidates(model, group):
        env = RaceEnv(model, include_pace=pace)
        for case in cases:
            run = rollout(env, agent, case.scenario)
            actions = "".join(map(str, run["actions"]))
            rows.append((case.family, case.seed, name, seed, run["seconds"], actions))
        print(name, seed, "complete", flush=True)
    pd.DataFrame(rows, columns=COLUMNS).to_csv(group_path(group), index=False)


def read(path=DATA):
    return pd.read_csv(path, dtype={"actions": str}, float_precision="round_trip")


def validate(data):
    table = data.pivot(index=["family", "case"], columns=["agent", "seed"], values="seconds")
    pairs = {(name, 0) for name in ("fixed", "rolling_age", "rolling_pace")}
    pairs.update((k, s) for k in KINDS for s in RUNS)
    pairs.update((k, s) for k in ("plain_dqn", "q_age", "q_pace") for s in SEEDS)
    cases = {(f, 300000000 + j * 1000000 + i)
             for j, f in enumerate(FAMILIES) for i in range(START, START + N)}
    if (set(table.index) != cases or set(table.columns) != pairs
            or not np.isfinite(table.values).all() or (table.values <= 0).any()
            or not data.actions.str.fullmatch("[0-3]{61}0", na=False).all()):
        raise ValueError("Invalid cases, pairs, times or schedules")
    return table


def collect():
    frame = pd.concat([read(group_path(g)) for g in range(5)], ignore_index=True)
    validate(frame)
    frame.to_csv(DATA, index=False, compression={"method": "gzip", "mtime": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=["seal", "collect", "0", "1", "2", "3", "4"])
    op = parser.parse_args().operation
    if op == "seal":
        seal()
    elif op == "collect":
        collect()
    else:
        score(int(op))
