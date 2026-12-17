"""Compare race data coverage and select chronological circuit splits."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from audit_openf1_race import COMPOUND_COLORS, join_laps, plt
from fetch_candidate_races import CANDIDATE_CIRCUITS, YEARS


COMPOUNDS = tuple(COMPOUND_COLORS)
DEPLOYMENTS = {
    "SAFETY CAR DEPLOYED": "SC",
    "VIRTUAL SAFETY CAR DEPLOYED": "VSC",
}


def neutralizations(
    control: pd.DataFrame, start: pd.Timestamp, finish: pd.Timestamp,
) -> tuple[list[tuple], int, int]:
    """Identify SC/VSC periods from deployment to track-wide clearance."""
    intervals = []
    active = None
    deployment_count = 0
    events = control.loc[control["date"].between(start, finish)]
    for row in events.sort_values("date").itertuples(index=False):
        if row.category == "SafetyCar" and row.message in DEPLOYMENTS:
            phase = DEPLOYMENTS[row.message]
            if active is not None and active[1] == phase:
                continue
            if active is not None:
                intervals.append((active[0], row.date, active[1]))
            active = (row.date, phase)
            deployment_count += 1
        elif (
            active is not None
            and row.category == "Flag"
            and row.scope == "Track"
            and (row.flag in ("CLEAR", "RED", "CHEQUERED")
                 or row.message == "GREEN FLAG")
        ):
            intervals.append((active[0], row.date, active[1]))
            active = None
    unclosed = int(active is not None)
    if active is not None:
        intervals.append((active[0], finish, active[1]))
    return intervals, deployment_count, unclosed


def audit_weekend(path: Path) -> tuple[dict, dict[str, pd.DataFrame]]:
    """Compute comparable coverage counts; no pace model is fitted."""
    raw = path.read_bytes()
    snapshot = json.loads(raw)
    session = snapshot["session"]
    tables = {key: pd.DataFrame(rows)
              for key, rows in snapshot["tables"].items()}
    laps = join_laps(tables["laps"], tables["stints"], tables["pit"])
    timed = laps.loc[laps["lap_duration"].gt(0)].copy()
    timed["date_end"] = timed["date_start"] + pd.to_timedelta(
        timed["lap_duration"], unit="s",
    )
    start, finish = timed["date_start"].min(), timed["date_end"].max()
    if pd.isna(start) or pd.isna(finish):
        raise ValueError(f"{path.name} has no valid race window.")

    race_control = tables["race_control"].copy()
    race_control["date"] = pd.to_datetime(
        race_control["date"], utc=True, format="mixed",
    )
    periods, sc_count, unclosed = neutralizations(
        race_control, start, finish,
    )
    pits = tables["pit"].copy()
    pits["date"] = pd.to_datetime(pits["date"], utc=True, format="mixed")
    if "lane_duration" not in pits.columns:
        pits["lane_duration"] = pits["pit_duration"]
    timed["overlaps_neutralization"] = False
    pits["during_neutralization"] = False
    for begin, end, _ in periods:
        timed["overlaps_neutralization"] |= (
            timed["date_start"].lt(end) & timed["date_end"].gt(begin)
        )
        pits["during_neutralization"] |= (
            pits["date"].ge(begin) & pits["date"].lt(end)
        )

    laps["date_end"] = timed["date_end"]
    laps["overlaps_neutralization"] = (
        timed["overlaps_neutralization"].reindex(laps.index).astype("boolean")
    )
    laps["pace_screen_pass"] = (
        laps["pace_candidate"] & laps["overlaps_neutralization"].eq(False)
    ).fillna(False)
    candidates = laps.loc[laps["pace_screen_pass"]]
    weather = tables["weather"].copy()
    weather["date"] = pd.to_datetime(weather["date"], utc=True, format="mixed")
    rain = weather.loc[weather["date"].between(start, finish), "rainfall"]
    wet_stints = tables["stints"]["compound"].isin(
        ("INTERMEDIATE", "WET")
    ).sum()
    red_flags = race_control.loc[
        race_control["date"].between(start, finish)
        & race_control["category"].eq("Flag")
        & race_control["scope"].eq("Track")
        & race_control["flag"].eq("RED")
    ]

    record = {
        "year": session["year"],
        "circuit": session["circuit_short_name"],
        "session_key": session["session_key"],
        "snapshot": path.name,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "lap_rows": len(laps),
        "stint_match_pct": 100 * laps["stint_number"].notna().mean(),
        "weather_samples": int(rain.count()),
        "rain_samples": int(rain.eq(1).sum()),
        "wet_stints": int(wet_stints),
        "dry_weekend": bool(rain.count() and not rain.eq(1).any()
                            and wet_stints == 0),
        "red_flags": len(red_flags),
        "sc_vsc_deployments": sc_count,
        "unclosed_neutralizations": unclosed,
        "pit_records": len(pits),
        "sc_vsc_pits": int(pits["during_neutralization"].sum()),
        "sc_vsc_pace_excluded": int(
            (timed["pace_candidate"] & timed["overlaps_neutralization"]).sum()
        ),
    }
    for compound in COMPOUNDS:
        subset = candidates.loc[candidates["compound"].eq(compound)]
        prefix = compound.lower()
        record[f"{prefix}_laps"] = len(subset)
        record[f"{prefix}_stints"] = len(
            subset[["driver_number", "stint_number"]].drop_duplicates()
        )
    return record, {
        "laps": laps,
        "stints": tables["stints"],
        "pits": pits,
        "race_control": race_control,
        "weather": weather,
        "neutralizations": pd.DataFrame(
            periods, columns=["date_start", "date_end", "phase"],
        ).assign(session_key=session["session_key"]),
    }


def summarize_circuits(races: pd.DataFrame) -> pd.DataFrame:
    """Rank eligible circuits using training-season data coverage."""
    records = []
    for circuit, group in races.groupby("circuit", sort=False):
        training = group.loc[group["year"].eq(YEARS[0])].iloc[0]
        training_support = min(
            int(training[f"{c.lower()}_laps"]) for c in COMPOUNDS
        )
        training_stints = min(
            int(training[f"{c.lower()}_stints"]) for c in COMPOUNDS
        )
        eligibility = (
            tuple(sorted(group["year"])) == YEARS
            and group["dry_weekend"].all()
            and group["red_flags"].eq(0).all()
            and group["unclosed_neutralizations"].eq(0).all()
            and training_support > 0
        )
        records.append({
            "circuit": circuit,
            "eligible": bool(eligibility),
            "dry_weekends": int(group["dry_weekend"].sum()),
            "training_sc_vsc_pits": int(training["sc_vsc_pits"]),
            "min_training_compound_laps": training_support,
            "min_training_compound_stints": training_stints,
            "total_sc_vsc_deployments": int(group["sc_vsc_deployments"].sum()),
            "total_sc_vsc_pits": int(group["sc_vsc_pits"].sum()),
            **{f"training_{c.lower()}_laps": int(
                training[f"{c.lower()}_laps"]
            ) for c in COMPOUNDS},
        })
    summary = pd.DataFrame(records)
    summary["has_training_sc_pits"] = summary["training_sc_vsc_pits"].gt(0)
    return summary.sort_values(
        ["eligible", "has_training_sc_pits", "min_training_compound_stints",
         "min_training_compound_laps", "training_sc_vsc_pits", "circuit"],
        ascending=[False, False, False, False, False, True],
    ).reset_index(drop=True)


def plot_comparison(
    races: pd.DataFrame, summary: pd.DataFrame, selected: str | None,
    destination: Path,
) -> None:
    fig, axes = plt.subplot_mosaic(
        [["training", "training"], ["weekends", "pits"]],
        figsize=(12, 8.5), height_ratios=[1.15, 1], layout="constrained",
    )
    title = "Circuit coverage | 2023–2025"
    if selected:
        title += f" | Selected: {selected}"
    fig.suptitle(title, fontsize=18, fontweight="bold")
    circuits = list(summary["circuit"])
    years = list(YEARS)

    bars_ax = axes["training"]
    width = 0.24
    for index, compound in enumerate(COMPOUNDS):
        x = [i + (index - 1) * width for i in range(len(circuits))]
        counts = summary[f"training_{compound.lower()}_laps"]
        bars = bars_ax.bar(
            x, counts, width, color=COMPOUND_COLORS[compound],
            label=compound.title(),
        )
        bars_ax.bar_label(bars, padding=3, fontsize=9)
    bars_ax.set_xticks(range(len(circuits)), circuits)
    bars_ax.set_title("A. Candidate laps in training year (2023)", loc="left")
    bars_ax.set_ylabel("Laps excluding pit laps and SC/VSC periods")
    bars_ax.legend(frameon=False, ncols=3)
    bars_ax.margins(y=0.16)

    weekend_ax = axes["weekends"]
    statuses = []
    for circuit in circuits:
        group = races.loc[races["circuit"].eq(circuit)].set_index("year")
        statuses.append([
            "No weather" if group.loc[year, "weather_samples"] == 0 else (
            "Wet signal" if not group.loc[year, "dry_weekend"] else (
                "Red flag" if group.loc[year, "red_flags"] else (
                    "SC open" if group.loc[year, "unclosed_neutralizations"]
                    else "Dry"
                )
            ))
            for year in years
        ])
    status_colors = {"Dry": "#e1efdf", "Wet signal": "#d9e4f1",
                     "No weather": "#eeeeee",
                     "Red flag": "#f5d9d5", "SC open": "#f5e8c8"}
    table = weekend_ax.table(
        cellText=statuses, rowLabels=circuits, colLabels=years,
        cellColours=[[status_colors[s] for s in row] for row in statuses],
        cellLoc="center", bbox=[0.19, 0.08, 0.81, 0.78],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for cell in table.get_celld().values():
        cell.set_edgecolor("white")
    weekend_ax.axis("off")
    weekend_ax.set_title("B. Whole-weekend eligibility checks", loc="left")

    pits_ax = axes["pits"]
    bottoms = [0] * len(circuits)
    for year, color in zip(years, ("#283e59", "#608eaf", "#9bc6c1")):
        values = (races.loc[races["year"].eq(year)]
                  .set_index("circuit")["sc_vsc_pits"].reindex(circuits))
        pits_ax.bar(circuits, values, bottom=bottoms,
                    label=str(year), color=color)
        bottoms = [a + int(b) for a, b in zip(bottoms, values)]
    for index, total in enumerate(bottoms):
        pits_ax.annotate(
            str(total), (index, total), xytext=(0, 5),
            textcoords="offset points", ha="center",
        )
    pits_ax.set_title("C. Pit records timestamped during SC/VSC", loc="left")
    pits_ax.set_ylabel("Pit records")
    pits_ax.tick_params(axis="x", labelrotation=25)
    pits_ax.legend(frameon=False, ncols=3, loc="upper left")
    pits_ax.margins(y=0.2)
    for ax in (bars_ax, pits_ax):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    fig.savefig(destination, dpi=165, facecolor="white")
    plt.close(fig)


def plot_training_timeline(
    dataset: dict[str, pd.DataFrame], year: int, circuit: str,
    destination: Path,
) -> None:
    laps = dataset["laps"]
    start = laps["date_start"].min()
    finish = laps["date_end"].max()
    periods, _, _ = neutralizations(dataset["race_control"], start, finish)
    pits = dataset["pits"]

    fig, ax = plt.subplots(figsize=(11, 4.9), layout="constrained")
    labels = set()
    for begin, end, phase in periods:
        color = "#f0d6a4" if phase == "SC" else "#d5e4f0"
        ax.axvspan(
            (begin - start).total_seconds() / 60,
            (end - start).total_seconds() / 60,
            color=color, alpha=0.85,
            label=phase if phase not in labels else None,
        )
        labels.add(phase)
    for during, group in pits.groupby("during_neutralization"):
        ax.scatter(
            (group["date"] - start).dt.total_seconds() / 60,
            group["lane_duration"], s=42, edgecolors="white", linewidth=0.5,
            color="#85482d" if during else "#315b86", zorder=3,
            label="Pit record during SC/VSC" if during else "Other pit record",
        )
    ax.set(
        title=f"{circuit} {year} | Training-race pit timing",
        xlabel="Minutes since first recorded lap start",
        ylabel="Time in pit lane (s)",
    )
    ax.legend(frameon=False, ncols=2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)
    fig.savefig(destination, dpi=165, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir", type=Path,
        default=Path(__file__).resolve().parent / "output",
    )
    parser.add_argument(
        "--figures-dir", type=Path,
        default=Path(__file__).resolve().parent / "figures",
    )
    args = parser.parse_args()
    records = []
    datasets = {}
    for path in sorted(args.input_dir.glob("openf1_*.json")):
        session = json.loads(path.read_text(encoding="utf-8"))["session"]
        if (session["year"] in YEARS
                and session["circuit_short_name"] in CANDIDATE_CIRCUITS):
            record, dataset = audit_weekend(path)
            records.append(record)
            datasets[record["session_key"]] = dataset
    races = pd.DataFrame(records)
    expected = {(year, circuit) for year in YEARS
                for circuit in CANDIDATE_CIRCUITS}
    observed = set(zip(races["year"], races["circuit"])) if records else set()
    if observed != expected or len(records) != len(expected):
        parser.error(f"Incomplete candidate collection: {sorted(expected - observed)}")
    races = races.sort_values(["circuit", "year"])
    summary = summarize_circuits(races)
    eligible = summary.loc[summary["eligible"], "circuit"]
    selected = eligible.iloc[0] if not eligible.empty else None
    output = args.input_dir / "circuit_comparison"
    output.mkdir(exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    races.to_csv(output / "race_coverage.csv", index=False)
    summary.to_csv(output / "circuit_coverage.csv", index=False)
    plot_comparison(
        races, summary, selected, args.figures_dir / "comparison.png",
    )
    if selected:
        splits = races.loc[races["circuit"].eq(selected)].sort_values("year")
        selection = {
            "circuit": selected,
            "source": "OpenF1",
            "splits": [
                {"role": role, "year": int(row.year),
                 "session_key": int(row.session_key), "snapshot": row.snapshot,
                 "sha256": row.sha256}
                for role, row in zip(
                    ("train", "validation", "test"),
                    splits.itertuples(index=False),
                )
            ],
        }
        (output / "selection.json").write_text(
            json.dumps(selection, indent=2) + "\n", encoding="utf-8",
        )
        training = selection["splits"][0]
        plot_training_timeline(
            datasets[training["session_key"]], training["year"], selected,
            args.figures_dir / "training_pit_timeline.png",
        )
        for table in (
            "laps", "stints", "pits", "race_control", "weather",
            "neutralizations",
        ):
            frames = [
                datasets[split["session_key"]][table].assign(
                    year=split["year"], split=split["role"],
                    circuit=selected,
                )
                for split in selection["splits"]
            ]
            pd.concat(frames, ignore_index=True).to_csv(
                output / f"selected_{table}.csv", index=False,
            )
    print(summary.to_string(index=False))
    print(f"Selected circuit: {selected}")


if __name__ == "__main__":
    main()
