"""Plot the paired architecture comparison and deployment benchmarks."""
import matplotlib
import numpy as np
import pandas as pd

from dueling_eval import FAMILIES, HERE

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def render():
    effects = pd.read_csv(HERE / "dueling_effects.csv")
    seeds = pd.read_csv(HERE / "dueling_seeds.csv")
    paired = seeds[seeds.seed > 0].pivot(index=["seed", "family"],
                                        columns="agent", values="saved")
    diffs = (paired.dueling - paired.bins).unstack("family")
    diffs["balanced"] = diffs.mean(axis=1)
    primary = effects[effects.reference == "bins"].set_index("family")
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.5))
    fig.subplots_adjust(left=.13, right=.97, top=.76, bottom=.22, wspace=.4)
    fig.text(.04, .91, "Does a dueling head improve Double DQN?", size=18,
             color="#123750", weight="bold")
    fig.text(.04, .83, "Positive values favor dueling. The left panel resamples both "
             "training pairs and races. The right panel shows each pair.")
    for i, f in enumerate((*FAMILIES, "balanced")):
        row = primary.loc[f]
        left.plot([row.low, row.high], [i, i], lw=3, color="#31788a")
        left.scatter(row.saved, i, s=55, color="#15354b", zorder=3)
    left.set_yticks(range(4), ["Predictable wear", "Fast wear", "Safety car", "Equal mix"])
    left.set_ylim(3.5, -.5)
    left.set_xlabel("Seconds saved and 95% interval")
    right.barh(range(12), diffs.balanced, color=np.where(
        diffs.balanced > 0, "#00786d", "#b6512e"))
    right.set_yticks(range(12), diffs.index, fontsize=9)
    right.invert_yaxis()
    right.set_xlabel("Seconds saved across the equal mix")
    right.set_ylabel("Training seed")
    for ax in (left, right):
        ax.axvline(0, color="#15354b", lw=1)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="x", alpha=.2)
        ax.set_axisbelow(True)
    fig.text(.04, .05, "Each network trained for 6,000 races. All 12 pairs faced "
             "the same 1,024 unseen scenarios per family.")
    fig.savefig(HERE / "dueling.png", dpi=170)
    plt.close(fig)
    print("Pairs favoring dueling:", (diffs > 0).sum())
    print(seeds.groupby(["family", "agent"])[["stops", "first", "win", "back_to_back"]].mean())


if __name__ == "__main__":
    render()
