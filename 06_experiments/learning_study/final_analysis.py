"""Paired comparisons over independent training runs and shared races."""
import numpy as np
import pandas as pd

from final_eval import HERE, FAMILIES, KINDS, RUNS, N, read, validate

CONTRASTS = [(a, "fixed") for a in ("exact", "bins", "rolling_age", "rolling_pace",
                                    "q_age", "q_pace", "plain_dqn")]
CONTRASTS += [("exact", "bins"), ("exact", "rolling_pace")]


def resample(groups, draws=10000):
    """Cross paired training indices with independent within-family case draws.

    Arrays are case x run x contrast. Apply identical weights to every contrast.
    """
    rng = np.random.default_rng(91248)
    n = groups[0].shape[1]
    runs = rng.multinomial(n, np.full(n, 1 / n), size=draws) / n
    outputs = []
    for matrix in groups:
        count, _, columns = matrix.shape
        out = np.empty((draws, columns))
        for start in range(0, draws, 100):
            w = runs[start:start + 100]
            counts = rng.multinomial(count, np.full(count, 1 / count), size=len(w))
            # Resample cases before averaging with the paired seed weights.
            sampled = np.einsum("bc,csr->bsr", counts / count, matrix)
            out[start:start + len(w)] = np.einsum("bs,bsr->br", w, sampled)
        outputs.append(out)
    return np.stack(outputs)


def effects(table):
    groups = []
    for family in FAMILIES:
        local = table.loc[family]
        times = {}
        for agent in local.columns.levels[0]:
            arr = local[agent].values
            times[agent] = arr if agent in KINDS else arr.mean(axis=1, keepdims=True)
        matrix = np.stack([np.broadcast_to(times[b] - times[a], (N, len(RUNS)))
                           for a, b in CONTRASTS], axis=2)
        groups.append(matrix)
    distributions = resample(groups)
    rows = []
    for family, matrix, boot in zip((*FAMILIES, "balanced"),
                                    [*groups, np.concatenate(groups)],
                                    [*distributions, distributions.mean(axis=0)], strict=True):
        for j, (agent, ref) in enumerate(CONTRASTS):
            x = matrix[:, :, j]
            low, high = np.quantile(boot[:, j], [.025, .975])
            rows.append((family, agent, ref, x.mean(), low, high))
    return pd.DataFrame(rows, columns=["family", "agent", "reference", "saved", "low", "high"])


def behavior(data):
    fixed = data[data.agent == "fixed"].set_index("case").seconds
    result = data.copy()
    result["saved"] = result.case.map(fixed) - result.seconds
    result["win"] = result.saved > 1e-8
    result["stops"] = result.actions.str.count("[123]")
    result["first"] = result.actions.str.extract(r"^(0*)[123]", expand=False).str.len() + 1
    result["back_to_back"] = result.actions.str.contains("[123]{2}")
    return result.groupby(["family", "agent", "seed"]).agg(
        saved=("saved", "mean"), stops=("stops", "mean"), first=("first", "mean"),
        win=("win", "mean"), back_to_back=("back_to_back", "mean"),
        p05_saved=("saved", lambda x: x.quantile(.05))).reset_index()


def main():
    data = read()
    summary = effects(validate(data))
    detailed = behavior(data)
    summary.to_csv(HERE / "final_effects.csv", index=False, float_format="%.8f")
    detailed.to_csv(HERE / "final_seeds.csv", index=False, float_format="%.8f")
    print(summary[(summary.agent == "exact") | (summary.family == "balanced")].round(3))
    paired = detailed[detailed.agent.isin(KINDS)].pivot(
        index=["family", "seed"], columns="agent", values="saved")
    paired["difference"] = paired.exact - paired.bins
    print(paired.groupby("seed").mean().round(2))
    print(detailed[detailed.agent == "exact"].groupby("family").mean(numeric_only=True).round(3))


if __name__ == "__main__":
    main()
