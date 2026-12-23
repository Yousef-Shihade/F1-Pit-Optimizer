"""Disjoint validation and test evaluation for the training duration study."""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from budget_train import BASE, MODELS, SEEDS, FROZEN, path
from dueling import DuelingPolicy, PacePolicy
from final_eval import (HERE, OUT, FAMILIES, RaceModel, RaceEnv, scenario_case,
                        policies, rollout, read, verify)

SPLITS = {"validation": (810000, 128), "test": (820000, 1024)}
LOCK = HERE / "budget_selection.json"
HASHES = FROZEN / "budget_sha256.json"


def records(split):
    return HERE / f"budget_{split}.csv.gz"


def part(split, group):
    return OUT / f"budget_{split}_{group}.csv"


def config(split, extended):
    if split == "validation":
        return {k: (*BASE, 48000) if extended else BASE for k in MODELS}
    choice = json.loads(LOCK.read_text())
    if choice["extend"] and not choice["extended"]:
        raise ValueError("Complete extended validation before testing")
    verify(records("validation"), choice["validation_sha256"])
    return {k: sorted({6000, b}) for k, b in choice["selected"].items()}


def agents(model, budgets, group):
    if group == 0:
        for name, seed, policy, pace in policies(model):
            if name in ("fixed", "rolling_pace"):
                yield name, 0, seed, policy, pace
        return
    hashes = json.loads(HASHES.read_text())
    for seed in SEEDS[group - 1::3]:
        for kind, checkpoints in budgets.items():
            cls = DuelingPolicy if kind == "dueling" else PacePolicy
            for budget in checkpoints:
                file = path(kind, seed, budget)
                verify(file, hashes[file.name])
                yield kind, budget, seed, cls.load(file), True


def score(split, budgets, group):
    model = RaceModel.load()
    start, n = SPLITS[split]
    cases = [scenario_case(model, split, f, start + i) for f in FAMILIES for i in range(n)]
    rows = []
    for kind, budget, seed, policy, pace in agents(model, budgets, group):
        env = RaceEnv(model, include_pace=pace)
        for case in cases:
            result = rollout(env, policy, case.scenario)
            actions = "".join(map(str, result["actions"]))
            rows.append((case.family, case.seed, kind, budget, seed, result["seconds"], actions))
        print(split, kind, budget, seed, flush=True)
    pd.DataFrame(rows, columns=["family", "case", "agent", "budget", "seed",
                                "seconds", "actions"]).to_csv(part(split, group), index=False)


def validate(data, split, budgets):
    start, count = SPLITS[split]
    namespace = 200000000 if split == "validation" else 300000000
    cases = {(f, namespace + j * 1000000 + i)
             for j, f in enumerate(FAMILIES) for i in range(start, start + count)}
    keys = {(k, b, s) for k, bs in budgets.items() for b in bs for s in SEEDS}
    keys.update({("fixed", 0, 0), ("rolling_pace", 0, 0)})
    times = data.pivot(index=["family", "case"], columns=["agent", "budget", "seed"],
                       values="seconds")
    if (set(times.index) != cases or set(times.columns) != keys
            or not np.isfinite(times.values).all() or (times.values <= 0).any()
            or not data.actions.str.fullmatch("[0-3]{61}0", na=False).all()):
        raise ValueError("Unpaired or invalid race records")
    return times.sort_index(axis=1)


def select(times, extended):
    selected, extend = {}, False
    fixed = times["fixed", 0, 0]
    for kind in MODELS:
        gains = times[kind].rsub(fixed, axis=0).mean().unstack("seed")
        change = gains.loc[24000] - gains.loc[12000]
        extend |= bool(change.mean() >= 0.25 and (change > 0).sum() >= 4)
        selected[kind] = int(gains.mean(axis=1).idxmax())
        print(kind, gains.round(2), gains.mean(axis=1).round(3), sep="\n")
    if extended and not extend:
        raise ValueError("Unexpected 48k extension")
    return dict(extend=extend, extended=extended, selected=selected)


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=SPLITS)
    parser.add_argument("operation", choices=["seal", "collect", "0", "1", "2", "3"])
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    split, op = args.split, args.operation
    budgets = config(split, args.extended)
    if op == "seal":
        if split != "validation":
            raise ValueError("Seal only before validation")
        files = [path(k, s, b) for k, bs in budgets.items() for b in bs for s in SEEDS]
        HASHES.write_text(json.dumps({f.name: digest(f) for f in files}, indent=2) + "\n")
    elif op == "collect":
        data = pd.concat([read(part(split, i)) for i in range(4)], ignore_index=True)
        times = validate(data, split, budgets)
        data.to_csv(records(split), index=False, compression={"method": "gzip", "mtime": 0})
        if split == "validation":
            lock = select(times, args.extended)
            lock["validation_sha256"] = digest(records(split))
            LOCK.write_text(json.dumps(lock, indent=2) + "\n")
            print(lock)
    else:
        score(split, budgets, int(op))


if __name__ == "__main__":
    main()
