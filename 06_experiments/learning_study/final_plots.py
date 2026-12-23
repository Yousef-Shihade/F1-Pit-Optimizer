"""Render final comparison figures from the published summary tables."""
import matplotlib
import numpy as np
import pandas as pd

from final_eval import HERE, FAMILIES, RUNS

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAVY = "#15354b"
TEAL = "#007b70"
ORANGE = "#b6512e"
NAMES = {"exact": "Exact-age DQN", "bins": "Binned DQN",
         "rolling_pace": "Rolling pace", "rolling_age": "Rolling age",
         "q_age": "Tabular age", "q_pace": "Tabular pace", "plain_dqn": "Original DQN"}
TITLES = ["Predictable wear", "Fast wear", "Safety car", "Equal mix"]


def layout(title, subtitle):
    fig, axes = plt.subplots(1, 4, figsize=(13, 5.4), sharey=True)
    fig.subplots_adjust(left=.14, right=.98, top=.75, bottom=.21, wspace=.14)
    fig.text(.035, .91, title, fontsize=18, color=NAVY, weight="bold")
    fig.text(.035, .83, subtitle, fontsize=11, color=NAVY)
    for ax, text in zip(axes, TITLES, strict=True):
        ax.set_title(text, fontsize=11, pad=12, weight="bold", color=NAVY)
        ax.axvline(0, color=NAVY, lw=1)
        ax.grid(axis="x", alpha=.18)
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.tick_params(length=0, pad=5)
        ax.set_axisbelow(True)
        ax.locator_params(axis="x", nbins=4)
    return fig, axes


def comparisons(effects):
    fig, axes = layout("How much time did each strategy save?",
                       "Positive values beat the fixed schedule. Lines show 95% bootstrap "
                       "intervals. Horizontal scales vary by panel.")
    fixed = effects[effects.reference == "fixed"].set_index(["family", "agent"])
    for family, ax in zip((*FAMILIES, "balanced"), axes, strict=True):
        for i, name in enumerate(NAMES):
            row = fixed.loc[(family, name), :]
            color = TEAL if name == "exact" else NAVY
            ax.plot([row.low, row.high], [i, i], color=color, lw=2)
            ax.scatter(row.saved, i, color=color, s=35)
        ax.set_yticks(range(len(NAMES)), NAMES.values())
        ax.set_ylim(len(NAMES) - .5, -.5)
        ax.set_xlabel("Seconds saved", labelpad=8)
    fig.text(.035, .035, "The two pace-aware DQNs include training variability. "
             "Earlier policies are fixed references. Each family contains 1,024 simulated races.")
    fig.savefig(HERE / "final_comparison.png", dpi=165)
    plt.close(fig)


def matched(seeds):
    fig, axes = layout("Does exact tire age help across training runs?",
                       "Each dot compares one matched pair. Positive values favor exact age. "
                       "The diamond shows the mean across 12 pairs.")
    table = seeds.pivot(index=["family", "seed"], columns="agent", values="saved")
    delta = (table.exact - table.bins).dropna().unstack("family").loc[list(RUNS)]
    delta["balanced"] = delta.mean(axis=1)
    extent = max(1, np.abs(delta.values).max() * 1.12)
    for family, ax in zip((*FAMILIES, "balanced"), axes, strict=True):
        values = delta[family].values
        colors = np.where(values >= 0, TEAL, ORANGE)
        ax.hlines(np.arange(12), 0, values, color=colors)
        ax.scatter(values, np.arange(12), color=colors, s=22)
        ax.scatter(values.mean(), 12.5, color=NAVY, marker="D", s=50)
        ax.set_yticks([*range(12), 12.5], [*map(str, RUNS), "Mean"])
        ax.set_ylim(13.3, -.8)
        ax.set_xlim(-extent, extent)
        ax.set_xlabel("Seconds saved", labelpad=8)
    fig.text(.035, .035, "Each pair shared its initial weights and training scenarios. "
             "The equal mix gives each family one third of the weight.")
    fig.savefig(HERE / "final_pairs.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    comparisons(pd.read_csv(HERE / "final_effects.csv"))
    matched(pd.read_csv(HERE / "final_seeds.csv"))
