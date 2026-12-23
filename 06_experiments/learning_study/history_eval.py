"""Evaluate the pace-history ablation on fresh paired test races."""
import argparse
import json

import numpy as np
import pandas as pd

from history_train import HistoryEnv, HistoryPolicy, DuelingPolicy, checkpoint
from budget_eval import (SEEDS, OUT, FROZEN, HERE, FAMILIES, RaceEnv, RaceModel,
                         policies, digest, path, scenario_case, verify, rollout, read)
from final_analysis import resample, behavior

MANIFEST = FROZEN / "history_sha256.json"
DATA = HERE / "history_races.csv.gz"
START, N = 910000, 1024
PAIRS = [("history", "control"), ("history", "fixed"), ("control", "fixed"),
         ("rolling_pace", "fixed"), ("history", "rolling_pace")]


def candidates(model, group):
    if group == 0:
        for name, seed, policy, pace in policies(model):
            if name in ("fixed", "rolling_pace"):
                yield name, seed, policy, RaceEnv(model, include_pace=pace)
        return
    extended = group > 2
    hashes = json.loads((MANIFEST if extended else FROZEN / "budget_sha256.json").read_text())
    for seed in SEEDS[(group - 1) % 2::2]:
        file = checkpoint(seed) if extended else path("dueling", seed, 24000)
        verify(file, hashes[file.name])
        if extended:
            yield "history", seed, HistoryPolicy.load(file), HistoryEnv(model)
        else:
            yield "control", seed, DuelingPolicy.load(file), RaceEnv(model, include_pace=True)


def part(group):
    return OUT / f"history_{group}.csv"


def score(group):
    model = RaceModel.load()
    cohort = [scenario_case(model, "test", f, START + i)
              for f in FAMILIES for i in range(N)]
    rows = []
    for name, seed, policy, env in candidates(model, group):
        for case in cohort:
            result = rollout(env, policy, case.scenario)
            rows.append((case.family, case.seed, name, seed, result["seconds"],
                         "".join(map(str, result["actions"]))))
        print(name, seed, "complete", flush=True)
    pd.DataFrame(rows, columns=["family", "case", "agent", "seed", "seconds",
                                "actions"]).to_csv(part(group), index=False)


def validate(data):
    table = data.pivot(index=["family", "case"], columns=["agent", "seed"], values="seconds")
    pairs = {("fixed", 0), ("rolling_pace", 0)}
    pairs.update((k, s) for k in ("control", "history") for s in SEEDS)
    cases = {(f, 300000000 + j * 1000000 + i)
             for j, f in enumerate(FAMILIES) for i in range(START, START + N)}
    if (set(table.index) != cases or set(table.columns) != pairs
            or not np.isfinite(table.values).all() or (table.values <= 0).any()
            or not data.actions.str.fullmatch("[0-3]{61}0", na=False).all()):
        raise ValueError("Invalid history study cohort")
    return table.sort_index(axis=1)


def analyze(data):
    table = validate(data)
    groups = []
    for family in FAMILIES:
        local = table.loc[family]
        groups.append(np.stack([np.broadcast_to(local[b].values - local[a].values,
                                                (N, len(SEEDS))) for a, b in PAIRS], axis=2))
    draws = resample(groups)
    rows = []
    for family, values, samples in zip((*FAMILIES, "balanced"),
                                       [*groups, np.concatenate(groups)],
                                       [*draws, draws.mean(axis=0)], strict=True):
        for j, (agent, ref) in enumerate(PAIRS):
            rows.append((family, agent, ref, values[:, :, j].mean(),
                         *np.quantile(samples[:, j], [.025, .975])))
    effects = pd.DataFrame(rows, columns=["family", "agent", "reference", "saved", "low", "high"])
    effects.to_csv(HERE / "history_effects.csv", index=False, float_format="%.8f")
    seeds = behavior(data)
    seeds.to_csv(HERE / "history_seeds.csv", index=False, float_format="%.8f")
    print(effects.round(3).to_string(index=False))
    print(seeds[seeds.family == "predictable_wear"].round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=["seal", "collect", "analyze", *map(str, range(5))])
    op = parser.parse_args().operation
    if op == "seal":
        hashes = {checkpoint(s).name: digest(checkpoint(s)) for s in SEEDS}
        MANIFEST.write_text(json.dumps(hashes, indent=2) + "\n")
    elif op == "collect":
        records = pd.concat([read(part(i)) for i in range(5)], ignore_index=True)
        validate(records)
        records.to_csv(DATA, index=False, compression={"method": "gzip", "mtime": 0})
        analyze(records)
    elif op == "analyze":
        analyze(read(DATA))
    else:
        score(int(op))
