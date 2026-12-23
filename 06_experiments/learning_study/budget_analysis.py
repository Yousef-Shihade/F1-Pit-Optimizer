"""Learning curves, matched comparisons and strategy behavior."""
import json

import matplotlib
import numpy as np
import pandas as pd

from budget_eval import HERE, LOCK, FAMILIES, SEEDS, records, read, config, validate
from final_analysis import resample

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"standard": "#29648a", "dueling": "#c35229"}
LABELS = {"standard": "Standard", "dueling": "Dueling"}
TITLES = ["Predictable wear", "Fast wear", "Safety car", "Equal mix"]


def summarize(data):
    frame = data.copy()
    fixed = frame[frame.agent == "fixed"].set_index("case").seconds
    frame["saved"] = frame.case.map(fixed) - frame.seconds
    frame["stops"] = frame.actions.str.count("[123]")
    frame["first"] = frame.actions.str.extract("^(0*)[123]", expand=False).str.len() + 1
    frame["win"] = frame.saved > 1e-8
    return frame.groupby(["agent", "budget", "seed", "family"])[
        ["saved", "first", "stops", "win"]].mean().reset_index()


def effects(times, choices):
    d = ("dueling", choices["dueling"])
    s = ("standard", choices["standard"])
    fixed, rolling = ("fixed", 0), ("rolling_pace", 0)
    pairs = [(d, ("dueling", 6000)), (s, ("standard", 6000)), (d, s),
             (d, fixed), (s, fixed), (rolling, fixed), (d, rolling), (s, rolling),
             (("dueling", 6000), fixed), (("standard", 6000), fixed)]
    pairs = [pair for pair in dict.fromkeys(pairs) if pair[0] != pair[1]]
    groups = []
    for f in FAMILIES:
        local = times.loc[f]
        groups.append(np.stack([np.broadcast_to(local[b].values - local[a].values,
                                                 (len(local), len(SEEDS))) for a, b in pairs], 2))
    draws = resample(groups)
    rows = []
    for name, values, boot in zip((*FAMILIES, "balanced"), [*groups, np.concatenate(groups)],
                                   [*draws, draws.mean(0)], strict=True):
        for j, (a, b) in enumerate(pairs):
            delta = values[:, :, j]
            rows.append((name, *a, *b, delta.mean(), *np.quantile(boot[:, j], [.025, .975])))
    return pd.DataFrame(rows, columns=["family", "agent", "budget", "reference",
                                       "reference_budget", "saved", "low", "high"])


def curves(frame):
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.8))
    fig.subplots_adjust(left=.065, right=.98, top=.72, bottom=.26, wspace=.31)
    fig.text(.035, .91, "How much does longer training help?", size=18, weight="bold")
    fig.text(.035, .82, "Validation seconds saved against fixed. Thin lines show six runs. "
             "Bold lines show their mean. Scales differ by panel.")
    for ax, f, title in zip(axes, (*FAMILIES, "balanced"), TITLES, strict=True):
        subset = frame if f == "balanced" else frame[frame.family == f]
        for kind, color in COLORS.items():
            table = subset[subset.agent == kind].pivot_table(index="budget", columns="seed",
                                                              values="saved")
            x = np.arange(len(table))
            ax.plot(x, table.values, color=color, alpha=.2, lw=1)
            ax.plot(x, table.mean(axis=1), marker="o", color=color, lw=2.5, label=LABELS[kind])
            ax.set_xticks(x, [f"{b // 1000}k" for b in table.index])
        baseline = subset[subset.agent == "rolling_pace"].saved.mean()
        ax.axhline(baseline, color="#00786d", ls="--", label="Rolling pace")
        ax.axhline(0, color="#333", lw=.8)
        ax.set_title(title, weight="bold")
        ax.set_xlabel("Training races")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Seconds saved")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.savefig(HERE / "budget_curves.png", dpi=170)
    plt.close(fig)


def decisions(frame, contrasts, choices):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5))
    fig.subplots_adjust(left=.13, right=.97, top=.72, bottom=.25, wspace=.42)
    fig.text(.04, .91, "Pit timing and independent race results", size=17, weight="bold")
    fig.text(.04, .82, "Left: predictable-wear validation. Right: selected checkpoints on "
             "fresh test races with 95% intervals.")
    for i, (kind, color) in enumerate(COLORS.items()):
        x = frame[(frame.family == "predictable_wear") & (frame.agent == kind)]
        table = x.pivot(index="budget", columns="seed", values="first")
        idx = np.arange(len(table))
        left.plot(idx, table.values, color=color, lw=1, alpha=.22)
        left.plot(idx, table.mean(axis=1), marker="o", color=color, label=LABELS[kind])
        left.set_xticks(idx, [f"{b // 1000}k" for b in table.index])
    left.axhline(28, color="#444", ls="--", label="Fixed")
    left.set(xlabel="Training races", ylabel="Mean first pit lap")
    left.legend(frameon=False, fontsize=9)
    for i, (name, budget, color) in enumerate([
        ("standard", choices["standard"], COLORS["standard"]),
        ("dueling", choices["dueling"], COLORS["dueling"]), ("rolling_pace", 0, "#00786d")]):
        subset = contrasts[(contrasts.agent == name) & (contrasts.budget == budget)
                           & (contrasts.reference == "fixed")]
        y = np.arange(4) + .21 * (i - 1)
        right.hlines(y, subset.low, subset.high, color=color, lw=2)
        label = f"{LABELS[name]} {budget // 1000}k" if budget else "Rolling pace"
        right.scatter(subset.saved, y, s=25, color=color, label=label)
    right.axvline(0, color="#555", lw=1)
    right.set_yticks(range(4), TITLES)
    right.invert_yaxis()
    right.set_xlabel("Seconds saved against fixed")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*right.get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.savefig(HERE / "budget_decisions.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    lock = json.loads(LOCK.read_text())
    summaries = {}
    for split in ("validation", "test"):
        frame = read(records(split))
        times = validate(frame, split, config(split, lock["extended"]))
        summaries[split] = summarize(frame)
        summaries[split].to_csv(HERE / f"budget_{split}_seeds.csv", index=False,
                                float_format="%.8f")
    result = effects(times, lock["selected"])
    result.to_csv(HERE / "budget_effects.csv", index=False, float_format="%.8f")
    print(result.round(3).to_string(index=False))
    curves(summaries["validation"])
    decisions(summaries["validation"], result, lock["selected"])
