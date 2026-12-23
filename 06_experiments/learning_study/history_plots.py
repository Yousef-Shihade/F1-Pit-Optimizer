"""Compare decision timing and elapsed-time trade-offs."""
import matplotlib
import numpy as np
import pandas as pd

from history_eval import HERE, FAMILIES, SEEDS

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAVY = "#193750"
TEAL = "#00786d"
ORANGE = "#bb5726"


def panels(title, note):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    fig.subplots_adjust(left=.125, right=.97, top=.74, bottom=.22, wspace=.4)
    fig.text(.04, .91, title, fontsize=17, weight="bold", color=NAVY)
    fig.text(.04, .83, note, fontsize=10, color=NAVY)
    for ax in axes:
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.grid(axis="x", alpha=.2)
        ax.set_axisbelow(True)
    return fig, axes


def render():
    data = pd.read_csv(HERE / "history_seeds.csv")
    effects = pd.read_csv(HERE / "history_effects.csv")
    fig, (left, right) = panels(
        "Does longer pace history help under predictable wear?",
        "Each row compares two networks trained on the same races. "
        "The fixed strategy pits at the end of lap 28.")
    subset = data[(data.family == FAMILIES[0]) & (data.seed > 0)]
    for ax, field, title, ref in [(left, "first", "Mean first pit lap", 28),
                                  (right, "saved", "Seconds saved against fixed", 0)]:
        table = subset.pivot(index="seed", columns="agent", values=field)
        ax.axvline(ref, ls="--", color=NAVY, lw=1)
        ax.hlines(SEEDS, table.control, table.history, color="#a0adbd", lw=2)
        for name, marker, color, label in [("control", "o", NAVY, "Three laps"),
                                           ("history", "D", TEAL, "Three + nine laps")]:
            ax.scatter(table[name], SEEDS, marker=marker, color=color, label=label, zorder=3)
        ax.set_yticks(SEEDS, list(map(str, SEEDS)))
        ax.set_ylim(max(SEEDS) + .5, min(SEEDS) - .5)
        ax.set_xlabel(title, labelpad=8)
    left.set_ylabel("Training seed")
    fig.legend(*left.get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.savefig(HERE / "history_timing.png", dpi=165)
    plt.close(fig)

    fig, axes = panels("Time gained or lost with longer pace history",
                       "Positive favors the extended network. Intervals resample six paired "
                       "training runs and 1,024 races per family.")
    for ax, ref, label in zip(axes, ["control", "fixed"],
                              ["Three-lap network", "Fixed strategy"], strict=True):
        rows = effects[(effects.agent == "history") & (effects.reference == ref)]
        for i, row in enumerate(rows.itertuples()):
            color = TEAL if row.saved > 0 else ORANGE
            ax.plot([row.low, row.high], [i, i], color=color, lw=3)
            ax.scatter(row.saved, i, color=color, s=50, zorder=3)
        ax.axvline(0, color=NAVY, lw=1)
        ax.set_title(label, weight="bold", pad=12)
        ax.set_yticks(range(4), ["Predictable", "Fast wear", "Safety car", "Equal mix"])
        ax.set_ylim(3.5, -.5)
        ax.set_xlabel("Seconds saved per race (95% interval)", labelpad=8)
    fig.text(.04, .045, "Each panel compares against the named reference and uses its own scale.")
    fig.savefig(HERE / "history_effects.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    render()
