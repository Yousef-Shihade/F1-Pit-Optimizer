"""Rebuild both figures directly from the paired race records."""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
LABELS = {
    "cold": "Zero-start Q",
    "shaped": "Shaping only",
    "dqn": "Double DQN",
    "initial": "Initial policy",
    "q_age": "Model Q",
    "rolling_age": "Rolling age",
    "rolling_pace": "Rolling pace*",
}
COLORS = ["#577390", "#577390", "#7546a0", "#bb6428", "#00786d",
          "#577390", "#577390"]
FAMILIES = ["predictable_wear", "fast_wear", "safety_car"]
TITLES = ["Predictable wear", "Fast wear", "Safety car"]
plt.rcParams.update({"text.color": "#162c43", "axes.labelcolor": "#162c43",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "font.size": 10})


def layout(headline, subtitle):
    fig, axes = plt.subplots(1, 3, figsize=(12, 5), sharey=True)
    fig.subplots_adjust(left=.15, top=.73, bottom=.2, right=.97, wspace=.15)
    fig.text(.035, .91, headline, size=17, weight="bold")
    fig.text(.035, .845, subtitle, size=11)
    fig.text(.035, .035, "* Rolling pace also observes recent pace residuals. "
             "All other policies use age-based information or a fixed schedule.")
    for ax, title in zip(axes, TITLES):
        ax.set_title(title, weight="bold", pad=12)
        ax.set_yticks(range(7), LABELS.values())
        ax.set_ylim(6.5, -.5)
        ax.tick_params(length=0, pad=6)
        ax.grid(axis="x", alpha=.2)
        ax.set_axisbelow(True)
    return fig, axes


def render():
    effects = pd.read_csv(HERE / "effects.csv")
    fixed = effects[effects.reference == "fixed"].set_index(["family", "policy"])
    data = pd.read_csv(HERE / "races.csv.gz")
    fig, axes = layout("Race time saved against the fixed schedule",
                       "Positive values are faster. Intervals cover 95% of paired "
                       "bootstrap estimates. Each panel uses its own scale.")
    for ax, family in zip(axes, FAMILIES):
        ax.axvline(0, color="#233d57", lw=1)
        for i, name in enumerate(LABELS):
            row = fixed.loc[(family, name), :]
            ax.plot([row.low, row.high], [i, i], color=COLORS[i], lw=2)
            ax.scatter(row.saved, i, color=COLORS[i], zorder=3)
        ax.set_xlabel("Seconds saved per race", labelpad=9)
    fig.savefig(HERE / "savings.png", dpi=180)
    plt.close(fig)
    fig, axes = layout("When does each strategy first pit?",
                       "Dots show medians. Lines span the 10th to 90th percentiles "
                       "across races and seeds. The dashed line marks lap 28.")
    for ax, family in zip(axes, FAMILIES):
        ax.axvline(28, color="#233d57", lw=1, ls="--")
        ax.set_xlim(0, 63)
        for i, name in enumerate(LABELS):
            group = data[(data.family == family) & (data.policy == name)]
            low, mid, high = group.first_stop.quantile([.1, .5, .9])
            ax.plot([low, high], [i, i], color=COLORS[i], lw=2)
            ax.scatter(mid, i, color=COLORS[i], zorder=3)
        ax.set_xlabel("First pit lap", labelpad=9)
    fig.savefig(HERE / "stops.png", dpi=180)
    plt.close(fig)


def seed_results(data):
    fixed = data[data.policy == "fixed"].set_index("case").seconds
    data["saved"] = data["case"].map(fixed) - data.seconds
    group = data.groupby(["policy", "seed", "family"])
    results = group.agg(saved=("saved", "mean"), stops=("stops", "mean"),
                        median_first=("first_stop", "median")).reset_index()
    results.to_csv(HERE / "seeds.csv", index=False, float_format="%.6f")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    fig.subplots_adjust(left=.23, bottom=.18, top=.76, right=.94)
    fig.text(.04, .9, "Safety-car races: pit stops per race", size=17, weight="bold")
    fig.text(.04, .82, "Each dot averages 128 races. The fixed schedule always pits once.")
    subset = results[results.family == "safety_car"]
    methods = ["cold", "shaped", "dqn", "q_age"]
    for j, (seed, color) in enumerate(zip([17, 29, 43], ["#00786d", "#bb6428", "#7546a0"])):
        values = subset[subset.seed == seed].set_index("policy").loc[methods, "stops"]
        ax.scatter(values, np.arange(4) + (j - 1) * .17, label=f"Seed {seed}",
                   c=color, s=55, zorder=3)
    ax.set_yticks(range(4), [LABELS[m] for m in methods])
    ax.set_ylim(3.5, -.5)
    ax.axvline(1, ls="--", color="#162c43")
    ax.set_xlim(.8, 4.2)
    ax.grid(axis="x", alpha=.2)
    ax.tick_params(length=0, pad=7)
    ax.legend(loc="lower right", ncol=3, frameon=False)
    ax.set_xlabel("Mean number of stops", labelpad=8)
    fig.savefig(HERE / "frequency.png", dpi=180)
    plt.close(fig)


def sensitivity_plot():
    data = pd.read_csv(HERE / "sensitivity.csv")
    keys = ["rate", "interval", "budget", "seed"]
    by_seed = data.groupby(keys).saved.mean().unstack("budget")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True, sharex=True)
    fig.subplots_adjust(left=.22, top=.73, bottom=.22, right=.96)
    fig.text(.04, .9, "Double DQN sensitivity on validation races",
             size=16, weight="bold")
    fig.text(.04, .81, "Each dot averages 192 races for one training seed. "
             "Diamonds mark the three-seed mean.")
    for ax, budget in zip(axes, (1000, 3000)):
        values = by_seed[budget].unstack("seed")
        for i, row in enumerate(values.values):
            ax.scatter(row, i + np.array([-.11, 0, .11]), color="#577390", s=32)
            ax.scatter(row.mean(), i, color="#bb6428", marker="D", s=44)
        ax.set_yticks(range(4), [f"{lr:g}  /  {n}" for lr, n in values.index])
        ax.axvline(0, lw=1, color="#162c43")
        ax.set_title(f"{budget:,} training races")
        ax.grid(axis="x", alpha=.2)
        ax.set_ylim(3.5, -.5)
        ax.set_xlabel("Seconds saved against fixed")
    fig.text(.04, .04, "Rows show Adam learning rate / updates between target copies.")
    fig.savefig(HERE / "sensitivity.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    sensitivity_plot()
    render()
    seed_results(pd.read_csv(HERE / "races.csv.gz"))
