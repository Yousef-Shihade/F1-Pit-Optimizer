"""Quantify how much each simulated strategy extrapolates historical tire ages."""
import matplotlib
import pandas as pd

from evaluate import ARTIFACTS, COMPOUNDS, OUTPUT, STAGE, calibrate
from analyze import LABELS, validate_pairs

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    data = calibrate.DATA_STAGE / "output/circuit_comparison"
    laps = calibrate.annotate_laps(calibrate.load_race("train", data))
    bounds = laps.loc[laps.clean_pace].groupby("compound").tyre_age_laps.agg(
        ["min", "max", "count"]
    )
    races = pd.read_csv(OUTPUT / "races.csv", dtype={"actions": str})
    validate_pairs(races)
    records = []
    for race in races.loc[races.condition.eq("nominal")].itertuples():
        compound = "MEDIUM"
        age = 0
        for action in race.actions:
            records.append((race.strategy, compound, age))
            if action == "0":
                age += 1
            else:
                compound = COMPOUNDS[int(action) - 1]
                age = 0
    frame = pd.DataFrame(records, columns=["strategy", "compound", "age"])
    frame = frame.join(bounds, on="compound", validate="m:1")
    frame["below"] = frame.age < frame["min"]
    frame["above"] = frame.age > frame["max"]
    counts = frame.groupby(["strategy", "compound"])[["below", "above"]].sum()
    per_race = counts.div(frame.groupby("strategy").size() / 62, level="strategy", axis=0)
    per_race.join(bounds, on="compound").to_csv(ARTIFACTS / "wear_support.csv")
    soft = per_race.xs("SOFT", level="compound").loc[["fixed", *LABELS]]
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    bars = ax.barh(["Fixed", *LABELS.values()], soft.above, color="#2b506d")
    ax.bar_label(bars, fmt="%.1f", padding=4)
    ax.set(xlim=(0, soft.above.max() * 1.14), xlabel="Mean laps per race",
           title=f"Soft-tire laps beyond the maximum clean training age "
                 f"({bounds.loc['SOFT', 'max']:.0f})")
    ax.invert_yaxis()
    ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(STAGE / "figures/wear_support.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
