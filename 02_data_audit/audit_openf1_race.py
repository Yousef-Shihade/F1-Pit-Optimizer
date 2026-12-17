"""Join OpenF1 laps to tire stints and plot one race's data coverage."""

import argparse
import json
from pathlib import Path
import sys

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


COMPOUND_COLORS = {"SOFT": "#ba3835", "MEDIUM": "#a86900", "HARD": "#516077"}
LAP_KEY = ["driver_number", "lap_number"]


def join_laps(
    laps: pd.DataFrame, stints: pd.DataFrame, pits: pd.DataFrame,
) -> pd.DataFrame:
    """Attach the stint to each lap using driver and inclusive lap bounds."""
    stint_fields = [
        "driver_number", "stint_number", "lap_start", "lap_end",
        "compound", "tyre_age_at_start",
    ]
    stints = stints[stint_fields].copy()
    if stints[["lap_start", "lap_end"]].isna().any(axis=None):
        raise ValueError("Stint boundaries are missing.")
    if stints["lap_end"].lt(stints["lap_start"]).any():
        raise ValueError("A stint ends before it starts.")
    stint_laps = stints.assign(lap_number=[
        range(start, end + 1)
        for start, end in zip(stints["lap_start"], stints["lap_end"])
    ]).explode("lap_number")
    stint_laps["lap_number"] = stint_laps["lap_number"].astype("int64")
    joined = laps.merge(stint_laps, on=LAP_KEY, how="left", validate="1:1")
    pit_laps = pits[LAP_KEY].drop_duplicates().assign(is_pit_in_lap=True)
    joined = joined.merge(pit_laps, on=LAP_KEY, how="left", validate="1:1")
    joined["is_pit_in_lap"] = joined["is_pit_in_lap"].eq(True)
    joined["date_start"] = pd.to_datetime(
        joined["date_start"], utc=True, format="mixed", errors="coerce",
    )
    joined["tyre_age_laps"] = (
        joined["tyre_age_at_start"] + joined["lap_number"] - joined["lap_start"]
    )
    joined["pace_candidate"] = (
        joined["lap_number"].gt(1)
        & joined["lap_duration"].gt(0)
        & joined["date_start"].notna()
        & joined["compound"].isin(COMPOUND_COLORS)
        & joined["tyre_age_laps"].ge(0)
        & joined["is_pit_out_lap"].eq(False)
        & ~joined["is_pit_in_lap"]
    )
    return joined.sort_values(LAP_KEY).reset_index(drop=True)


def plot_audit(
    title: str, driver: str, driver_laps: pd.DataFrame, compound_counts: dict,
    pits: pd.DataFrame, deployments: pd.DataFrame, start: pd.Timestamp,
    output: Path,
) -> None:
    """Plot coverage, an example of raw pace, and pit-lane timing."""
    fig, axes = plt.subplot_mosaic(
        [["coverage", "pace"], ["timeline", "timeline"]],
        figsize=(12, 8), height_ratios=[1.1, 1], layout="constrained",
    )
    fig.suptitle(title, fontsize=19, fontweight="bold")
    compounds = list(compound_counts)
    counts = list(compound_counts.values())
    coverage = axes["coverage"]
    bars = coverage.bar(
        compounds, counts, color=[COMPOUND_COLORS[c] for c in compounds],
        width=0.65,
    )
    coverage.bar_label(bars, padding=4)
    coverage.margins(y=0.16)
    coverage.set(title="A. Candidate laps by compound", ylabel="Candidate laps")

    pace = axes["pace"]
    for compound, rows in driver_laps.groupby("compound", sort=False):
        pace.scatter(
            rows["tyre_age_laps"], rows["lap_duration"], s=24, alpha=0.8,
            color=COMPOUND_COLORS[compound], label=compound.title(),
        )
    pace.legend(frameon=False)
    pace.set(
        title=f"B. Observed lap pace · {driver}",
        xlabel="Tire age at lap start (laps)", ylabel="Lap time (s)",
    )

    timeline = axes["timeline"]
    mins = (pits["date"] - start).dt.total_seconds() / 60
    timeline.scatter(mins, pits["lane_duration"], s=28, color="#315b86")
    for i, timestamp in enumerate(deployments["date"]):
        minute = (timestamp - start).total_seconds() / 60
        timeline.axvline(
            minute, color="#ba3835", linestyle="--", alpha=0.65,
            label="SC/VSC deployment" if i == 0 else None,
        )
    if deployments.empty:
        timeline.text(
            0.98, 0.94, "No SC/VSC deployment recorded",
            transform=timeline.transAxes, ha="right", va="top",
            color="#4e596a",
        )
    else:
        timeline.legend(frameon=False)
    timeline.set(
        title="C. Recorded pit-lane times",
        xlabel="Minutes since first recorded lap start",
        ylabel="Time in pit lane (s)",
    )
    for ax in axes.values():
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
    fig.savefig(output, dpi=165, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--driver", type=int, default=16)
    args = parser.parse_args()
    snapshot = json.loads(args.snapshot.read_text(encoding="utf-8"))
    session = snapshot["session"]
    tables = {k: pd.DataFrame(v) for k, v in snapshot["tables"].items()}
    laps = join_laps(tables["laps"], tables["stints"], tables["pit"])

    pits = tables["pit"].copy()
    pits["date"] = pd.to_datetime(pits["date"], utc=True, format="mixed")
    if "lane_duration" not in pits.columns:
        pits["lane_duration"] = pits["pit_duration"]
    pace_laps = laps.loc[laps["pace_candidate"]]
    compound_counts = (
        pace_laps["compound"].value_counts()
        .reindex(COMPOUND_COLORS, fill_value=0).to_dict()
    )
    driver_laps = pace_laps.loc[pace_laps["driver_number"].eq(args.driver)]
    if driver_laps.empty:
        parser.error(
            f"Driver {args.driver} has no pace candidates in this race."
        )
    driver_names = tables["drivers"].set_index("driver_number")["full_name"]
    driver = driver_names.get(args.driver, f"Driver {args.driver}").title()

    race_control = tables["race_control"].copy()
    race_control["date"] = pd.to_datetime(
        race_control["date"], utc=True, format="mixed",
    )
    start = laps["date_start"].min()
    timed_laps = laps.loc[laps["lap_duration"].gt(0)]
    finish = (
        timed_laps["date_start"]
        + pd.to_timedelta(timed_laps["lap_duration"], unit="s")
    ).max()
    deployments = race_control.loc[
        race_control["category"].eq("SafetyCar")
        & race_control["message"].str.contains(
            "SAFETY CAR DEPLOYED", case=False, na=False,
        )
        & race_control["date"].between(start, finish)
    ]
    weather = tables["weather"].copy()
    weather["date"] = pd.to_datetime(weather["date"], utc=True, format="mixed")
    weather = weather.loc[weather["date"].between(start, finish)]
    lane_times = pits["lane_duration"].dropna()

    report = {
        "session": session,
        "sources": snapshot["sources"],
        "drivers": int(laps["driver_number"].nunique()),
        "lap_rows": len(laps),
        "laps_with_duration": int(laps["lap_duration"].notna().sum()),
        "laps_with_stint_match": int(laps["stint_number"].notna().sum()),
        "laps_with_start_timestamp": int(laps["date_start"].notna().sum()),
        "stint_rows": len(tables["stints"]),
        "pace_candidates_by_compound": compound_counts,
        "pit_records": len(pits),
        "pit_records_with_lane_duration": int(pits["lane_duration"].count()),
        "median_pit_lane_seconds": (
            None if lane_times.empty else float(lane_times.median())
        ),
        "race_control_rows": len(race_control),
        "sc_vsc_deployments": len(deployments),
        "in_race_weather_samples": int(weather["rainfall"].notna().sum()),
        "in_race_samples_reporting_rain": int(weather["rainfall"].eq(1).sum()),
        "plot_driver": driver,
    }
    output = args.snapshot.parent / f"openf1_{session['session_key']}_audit"
    output.mkdir(exist_ok=True)
    plot_audit(
        f"{session['circuit_short_name']} {session['year']} · OpenF1 data audit",
        driver, driver_laps, compound_counts, pits, deployments, start,
        output / "race_audit.png",
    )
    laps.to_csv(output / "joined_laps.csv", index=False)
    summary = json.dumps(report, indent=2, allow_nan=False) + "\n"
    (output / "coverage.json").write_text(summary, encoding="utf-8")
    print(summary, end="")
    print(f"Audit outputs: {output}")


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="backslashreplace")
    main()
