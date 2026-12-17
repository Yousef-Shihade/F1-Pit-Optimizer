"""Export one FastF1 race and summarize the data available for calibration."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import fastf1
import pandas as pd
from fastf1.exceptions import DataNotLoadedError


DRY_COMPOUNDS = ("SOFT", "MEDIUM", "HARD")
LAP_FIELDS = (
    "DriverNumber", "LapNumber", "LapStartTime", "LapTime", "Stint",
    "Compound", "TyreLife", "PitInTime", "PitOutTime", "TrackStatus",
    "IsAccurate", "Deleted",
)


def summarize_coverage(
    laps: pd.DataFrame,
    track_status: pd.DataFrame,
    weather: pd.DataFrame,
) -> dict:
    """Count available observations without estimating model parameters."""
    for label, frame, fields in (
        ("laps", laps, LAP_FIELDS),
        ("track status", track_status, ("Time", "Status")),
        ("weather", weather, ("Rainfall",)),
    ):
        missing = set(fields).difference(frame.columns)
        if frame.empty or missing:
            raise ValueError(
                f"Incomplete {label} feed. Missing columns: {sorted(missing)}"
            )

    if not track_status[["Time", "Status"]].notna().all(axis=None):
        raise ValueError("Track status contains a missing timestamp or status")
    if not track_status["Time"].is_monotonic_increasing:
        raise ValueError("Track status timestamps are out of order")

    pace_laps = laps.loc[
        laps["DriverNumber"].notna()
        & laps["LapNumber"].gt(1)
        & laps["LapStartTime"].notna()
        & laps["LapTime"].gt(pd.Timedelta(0))
        & laps["Stint"].notna()
        & laps["Compound"].isin(DRY_COMPOUNDS)
        & laps["TyreLife"].gt(0)
        & laps["PitInTime"].isna()
        & laps["PitOutTime"].isna()
        & laps["TrackStatus"].astype("string").eq("1")
        & laps["IsAccurate"].eq(True)
        & laps["Deleted"].eq(False)
    ]
    stint_keys = ["DriverNumber", "Stint", "Compound"]
    return {
        "lap_rows": len(laps),
        "drivers": int(laps["DriverNumber"].nunique()),
        "non_null_lap_fields": laps[list(LAP_FIELDS)].count().to_dict(),
        "duplicate_driver_lap_rows": int(
            laps.duplicated(["DriverNumber", "LapNumber"], keep=False).sum()
        ),
        "pit_entry_rows": int(laps["PitInTime"].count()),
        "pit_exit_rows": int(laps["PitOutTime"].count()),
        "pace_laps": len(pace_laps),
        "pace_laps_by_compound": (
            pace_laps.groupby("Compound").size()
            .reindex(DRY_COMPOUNDS, fill_value=0).to_dict()
        ),
        "pace_stints_by_compound": (
            pace_laps[stint_keys].drop_duplicates().groupby("Compound").size()
            .reindex(DRY_COMPOUNDS, fill_value=0).to_dict()
        ),
        "track_status_rows": len(track_status),
        "track_status_codes": sorted(set(track_status["Status"].astype(str))),
        "weather_rows": len(weather),
        "weather_rows_with_rain_data": int(weather["Rainfall"].count()),
        "weather_rows_reporting_rain": int(weather["Rainfall"].eq(True).sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("year", type=int)
    parser.add_argument("event", help="Exact Grand Prix name")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "output",
    )
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    cache_dir = output_dir / "fastf1_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.configure(cache_dir=str(cache_dir))
    race = fastf1.get_session(args.year, args.event, "R")
    event_name = str(race.event["EventName"])
    if event_name.casefold() != args.event.strip().casefold():
        parser.error(
            f"FastF1 matched {event_name!r}. Use the exact Grand Prix name."
        )
    round_number = int(race.event["RoundNumber"])
    destination = output_dir / f"{args.year}_round_{round_number:02d}"
    if destination.exists():
        parser.error(
            f"{destination} already exists. Use --output-dir to export again."
        )

    race.load(laps=True, telemetry=False, weather=True, messages=True)
    try:
        laps = race.laps
        track_status = race.track_status
        race_control = race.race_control_messages
        weather = race.weather_data
    except DataNotLoadedError:
        parser.exit(
            1,
            "FastF1 did not load all required timing feeds. Review its logs "
            "and run from a terminal with a valid F1TV sign-in. See the "
            "authentication notes in 02_data_audit/README.md.\n",
        )

    coverage = {
        "fastf1_version": fastf1.__version__,
        "year": args.year,
        "event": event_name,
        "round_number": round_number,
        "session": race.name,
        "race_control_message_rows": len(race_control),
        **summarize_coverage(laps, track_status, weather),
    }

    with TemporaryDirectory(dir=output_dir) as temp_dir:
        export = Path(temp_dir) / "race"
        export.mkdir()
        for name, table in (
            ("laps", laps),
            ("track_status", track_status),
            ("race_control_messages", race_control),
            ("weather", weather),
        ):
            table.to_csv(export / f"{name}.csv", index=False)
        report = json.dumps(coverage, indent=2) + "\n"
        (export / "coverage.json").write_text(report, encoding="utf-8")
        export.rename(destination)
    print(report, end="")
    print(f"Export saved to {destination}")


if __name__ == "__main__":
    main()
