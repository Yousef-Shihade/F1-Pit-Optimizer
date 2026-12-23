"""Score controls and the dueling extension on disjoint simulator cases."""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from dueling import DuelingPolicy, checkpoint
from final_eval import (COLUMNS, FAMILIES, FROZEN, HERE, MANIFEST, N, OUT, RUNS,
                        PacePolicy, RaceEnv, RaceModel, file, policies, read,
                        rollout, scenario_case, verify)
from final_analysis import behavior, resample

START = 700000
DATA = HERE / "dueling_races.csv.gz"
HASHES = FROZEN / "dueling_sha256.json"
PAIRS = [("dueling", "bins"), ("dueling", "fixed"), ("bins", "fixed"),
         ("rolling_pace", "fixed"), ("dueling", "rolling_pace")]


def seal():
    digests = {checkpoint(s).name: hashlib.sha256(checkpoint(s).read_bytes()).hexdigest()
               for s in RUNS}
    HASHES.write_text(json.dumps(digests, indent=2) + "\n")


def candidates(model, group):
    if group == 0:
        for name, seed, agent, pace in policies(model):
            if name in ("fixed", "rolling_pace"):
                yield name, seed, agent, pace
        return
    kind = "bins" if group < 4 else "dueling"
    hashes = json.loads((MANIFEST if kind == "bins" else HASHES).read_text())
    for seed in RUNS[(group - 1) % 3::3]:
        path = file(kind, seed) if kind == "bins" else checkpoint(seed)
        verify(path, hashes[path.name])
        cls = PacePolicy if kind == "bins" else DuelingPolicy
        yield kind, seed, cls.load(path), True


def part(group):
    return OUT / f"dueling_group_{group}.csv"


def score(group):
    model = RaceModel.load()
    cases = [scenario_case(model, "test", f, START + i)
             for f in FAMILIES for i in range(N)]
    rows = []
    for name, seed, policy, pace in candidates(model, group):
        env = RaceEnv(model, include_pace=pace)
        for case in cases:
            run = rollout(env, policy, case.scenario)
            actions = "".join(map(str, run["actions"]))
            rows.append((case.family, case.seed, name, seed, run["seconds"], actions))
        print(name, seed, "complete", flush=True)
    pd.DataFrame(rows, columns=COLUMNS).to_csv(part(group), index=False)


def validate(data):
    table = data.pivot(index=["family", "case"], columns=["agent", "seed"], values="seconds")
    pairs = {("fixed", 0), ("rolling_pace", 0)}
    pairs.update((k, s) for k in ("bins", "dueling") for s in RUNS)
    cases = {(f, 300000000 + j * 1000000 + i)
             for j, f in enumerate(FAMILIES) for i in range(START, START + N)}
    if (set(table.index) != cases or set(table.columns) != pairs
            or not np.isfinite(table.values).all() or (table.values <= 0).any()
            or not data.actions.str.fullmatch("[0-3]{61}0", na=False).all()):
        raise ValueError("Invalid dueling study cohort")
    return table


def analyze(data):
    table = validate(data)
    groups = []
    for family in FAMILIES:
        local = table.loc[family]
        groups.append(np.stack([np.broadcast_to(local[b].values - local[a].values,
                                                 (N, len(RUNS))) for a, b in PAIRS], axis=2))
    draws = resample(groups)
    rows = []
    for family, values, samples in zip((*FAMILIES, "balanced"),
                                       [*groups, np.concatenate(groups)],
                                       [*draws, draws.mean(axis=0)], strict=True):
        for j, (agent, ref) in enumerate(PAIRS):
            rows.append((family, agent, ref, values[:, :, j].mean(),
                         *np.quantile(samples[:, j], [.025, .975])))
    effects = pd.DataFrame(rows, columns=["family", "agent", "reference", "saved", "low", "high"])
    effects.to_csv(HERE / "dueling_effects.csv", index=False, float_format="%.8f")
    seeds = behavior(data)
    seeds.to_csv(HERE / "dueling_seeds.csv", index=False, float_format="%.8f")
    print(effects.round(3).to_string(index=False))
    print(seeds[seeds.seed > 0].groupby(["seed", "agent"]).saved.mean().unstack().round(2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=["seal", "collect", "analyze", *map(str, range(7))])
    op = parser.parse_args().operation
    if op == "seal":
        seal()
    elif op == "collect":
        records = pd.concat([read(part(i)) for i in range(7)], ignore_index=True)
        validate(records)
        records.to_csv(DATA, index=False, compression={"method": "gzip", "mtime": 0})
        analyze(records)
    elif op == "analyze":
        analyze(read(DATA))
    else:
        score(int(op))
