"""Crossed bootstrap for independent learners facing the same races."""
import argparse

import matplotlib
import numpy as np
import pandas as pd

from replicate import HERE, OUT, SEEDS, COUNTS

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = HERE / "replication.csv.gz"


def matrices(data):
    index = ["family", "case"]
    times = data.pivot(index=index, columns="seed", values="seconds")
    stops = data.pivot(index=index, columns="seed", values="stops")
    expected = {(f, 300050000 + j * 1000000 + i)
                for j, (f, n) in enumerate(COUNTS.items()) for i in range(n)}
    if (set(times.index) != expected or tuple(times.columns) != (0, *SEEDS)
            or not np.isfinite(times.values).all() or (times.values <= 0).any()
            or stops.isna().any().any()):
        raise ValueError("Incomplete or mislabeled replication")
    gains = times.iloc[:, 1:].rsub(times[0], axis=0)
    changed = stops.iloc[:, 1:].ne(stops[0], axis=0)
    if (gains.abs().gt(1e-8) & ~changed).any().any():
        raise ValueError("Identical strategies produced different race times")
    return gains, changed


def bootstrap(groups, draws=10000):
    rng = np.random.default_rng(8042)
    n = len(SEEDS)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=draws) / n
    results = {}
    for family, matrix in groups.items():
        size = len(matrix)
        estimates = np.empty(draws)
        for start in range(0, draws, 100):
            batch = weights[start:start + 100]
            means = np.einsum("bs,cs->bc", batch, matrix)
            cases = rng.integers(size, size=means.shape)
            estimates[start:start + len(batch)] = np.take_along_axis(
                means, cases, axis=1).mean(axis=1)
        results[family] = estimates
    return results


def render(summary, groups):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), width_ratios=[1.2, 1])
    fig.subplots_adjust(left=.16, right=.97, bottom=.21, top=.74, wspace=.38)
    fig.text(.04, .91, "What did training add beyond initialization?",
             size=17, weight="bold", color="#173750")
    fig.text(.04, .83, "Positive values mean faster races. Intervals resample both "
             "training runs and race scenarios.", size=11)
    left, right = axes
    for i, row in enumerate(summary.itertuples()):
        left.plot([row.low, row.high], [i, i], lw=3, color="#387292")
        left.scatter(row.saved, i, s=55, color="#073958", zorder=3)
    left.set_yticks(range(4), ["Predictable wear", "Fast wear", "Safety car", "Equal mix"])
    left.set_ylim(3.5, -.5)
    left.set_xlabel("Mean seconds saved and 95% interval")
    means = groups["safety_car"].mean(axis=0)
    right.barh(range(len(SEEDS)), means, color=np.where(means > 0, "#037b72", "#b04c2a"))
    right.set_yticks(range(len(SEEDS)), SEEDS, fontsize=8)
    right.set_ylabel("Training seed")
    right.set_xlabel("Seconds saved per safety-car race")
    for ax in axes:
        ax.axvline(0, lw=1, color="#26374d")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="x", alpha=.2)
        ax.set_axisbelow(True)
    fig.savefig(HERE / "replication.png", dpi=180)
    plt.close(fig)


def analyze(data):
    gains, changed = matrices(data)
    groups = {f: gains.loc[f].to_numpy() for f in COUNTS}
    draws = bootstrap(groups)
    rows, details = [], []
    for family, matrix in groups.items():
        per_seed = matrix.mean(axis=0)
        for seed, effect in zip(SEEDS, per_seed, strict=True):
            details.append((family, seed, effect, changed.loc[family][seed].mean()))
    combined = np.mean(list(draws.values()), axis=0)
    for family in (*COUNTS, "balanced"):
        subset = list(groups) if family == "balanced" else [family]
        gain = np.mean([groups[f].mean() for f in subset])
        interval = np.quantile(draws.get(family, combined), [.025, .975])
        fraction = np.mean([changed.loc[f].values.mean() for f in subset])
        rows.append((family, gain, *interval, fraction))
    summary = pd.DataFrame(rows, columns=["family", "saved", "low", "high", "changed"])
    summary.to_csv(HERE / "replication_effects.csv", index=False, float_format="%.8f")
    pd.DataFrame(details, columns=["family", "seed", "saved", "changed"]).to_csv(
        HERE / "replication_seeds.csv", index=False, float_format="%.8f")
    print(summary.to_string(index=False))
    print(groups["safety_car"].mean(axis=0))
    render(summary, groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true")
    if parser.parse_args().collect:
        records = pd.concat([pd.read_csv(OUT / f"replica_{s}.csv", float_precision="round_trip")
                             for s in (0, *SEEDS)], ignore_index=True)
        matrices(records)
        records.to_csv(DATA, index=False, compression={"method": "gzip", "mtime": 0})
    analyze(pd.read_csv(DATA, float_precision="round_trip"))
