"""Fit race dynamics on 2023 and assess transfer to the 2024 race."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from race_model import COMPOUNDS, PHASES, RaceModel

matplotlib.use("Agg")
import matplotlib.pyplot as plt


STAGE = Path(__file__).resolve().parent
DATA_STAGE = STAGE.parent / "02_data_audit"
COLORS = {"SOFT": "#b83936", "MEDIUM": "#a46b13", "HARD": "#526378"}
SECTOR_FIELDS = [f"duration_sector_{n}" for n in (1, 2, 3)]
WARMUP_LAPS = 5


def load_race(role: str, data_dir: Path) -> dict[str, pd.DataFrame]:
    """Select one frozen session and check its raw snapshot provenance."""
    manifest = json.loads(
        (DATA_STAGE / "race_split.json").read_text(encoding="utf-8")
    )
    split = next(row for row in manifest["splits"] if row["role"] == role)
    raw = data_dir.parent / split["snapshot"]
    if hashlib.sha256(raw.read_bytes()).hexdigest() != split["sha256"]:
        raise ValueError(f"Snapshot checksum changed for {role}: {raw.name}")
    tables = {}
    for name in ("laps", "pits", "race_control", "neutralizations"):
        frame = pd.read_csv(data_dir / f"selected_{name}.csv")
        frame = frame.loc[frame["split"].eq(role)].copy()
        if frame.empty and name != "neutralizations":
            raise ValueError(f"Missing historical records for {role} {name}")
        if not frame["session_key"].eq(split["session_key"]).all():
            raise ValueError(f"Session mismatch in {role} {name}")
        for field in ("date", "date_start", "date_end"):
            if field in frame:
                frame[field] = pd.to_datetime(
                    frame[field], utc=True, format="mixed",
                )
        tables[name] = frame
    return tables


def yellow_intervals(control: pd.DataFrame, finish: pd.Timestamp) -> list:
    """Conservatively mark track-wide periods with local sector yellows."""
    active = {}
    intervals = []
    for event in control.sort_values("date").itertuples(index=False):
        if event.category != "Flag":
            continue
        if event.scope == "Sector" and event.flag in (
            "YELLOW", "DOUBLE YELLOW",
        ):
            active.setdefault(event.sector, event.date)
        elif event.scope == "Sector" and event.flag in ("CLEAR", "GREEN"):
            begin = active.pop(event.sector, None)
            if begin is not None:
                intervals.append((begin, event.date))
        elif event.scope == "Track" and event.message == "TRACK CLEAR":
            intervals.extend((begin, event.date) for begin in active.values())
            active.clear()
    intervals.extend(
        (begin, finish) for begin in active.values() if begin < finish
    )
    return intervals


def annotate_laps(race: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compute phase fractions and a conservative clean-pace sample."""
    laps = race["laps"].copy()
    duration = laps["lap_duration"].where(laps["lap_duration"].gt(0))
    laps["yellow_overlap"] = False
    for begin, end in yellow_intervals(
        race["race_control"], laps["date_end"].max(),
    ):
        laps["yellow_overlap"] |= (
            laps["date_start"].lt(end) & laps["date_end"].gt(begin)
        )
    for phase in ("SC", "VSC"):
        seconds = pd.Series(0.0, index=laps.index)
        for period in race["neutralizations"].loc[
            race["neutralizations"]["phase"].eq(phase)
        ].itertuples(index=False):
            begin = laps["date_start"].clip(lower=period.date_start)
            end = laps["date_end"].clip(upper=period.date_end)
            overlap = (end - begin).dt.total_seconds().clip(lower=0)
            seconds += overlap.fillna(0)
        laps[f"{phase.lower()}_fraction"] = (
            seconds / duration
        ).clip(0, 1).fillna(0)
    sector_times = laps[SECTOR_FIELDS]
    laps["clean_pace"] = (
        laps["pace_screen_pass"].eq(True)
        & ~laps["yellow_overlap"]
        & sector_times.gt(0).all(axis=1)
        & sector_times.sum(axis=1).sub(laps["lap_duration"]).abs().le(0.1)
    )
    return laps


def design_matrix(laps: pd.DataFrame, drivers: list[int]) -> np.ndarray:
    progress = laps["lap_number"].to_numpy() - 1
    age = laps["tyre_age_laps"].to_numpy()
    compound = laps["compound"]
    columns = [
        np.ones(len(laps)), progress, compound.eq("SOFT"), compound.eq("HARD"),
        *[compound.eq(c).to_numpy() * age for c in COMPOUNDS],
        *[laps["driver_number"].eq(driver) for driver in drivers],
    ]
    return np.column_stack(columns).astype(float)


def fit_pace(train: pd.DataFrame) -> tuple[dict, pd.Series]:
    """Fit robust regression with nonnegative wear and declining lap trend."""
    drivers = sorted(map(int, train["driver_number"].unique()))
    matrix = design_matrix(train, drivers)
    target = train["lap_duration"].to_numpy()
    initial = np.zeros(matrix.shape[1])
    initial[:7] = [np.median(target), -0.03, -0.5, 0.5,
                   0.06, 0.04, 0.03]
    lower = np.full(len(initial), -np.inf)
    upper = np.full(len(initial), np.inf)
    upper[1] = 0
    lower[4:7] = 0

    def residual(weights: np.ndarray) -> np.ndarray:
        # Five pseudo-observations regularize driver intercepts.
        return np.r_[matrix @ weights - target, np.sqrt(5) * weights[7:]]

    result = least_squares(
        residual, initial, bounds=(lower, upper), loss="soft_l1",
        f_scale=1.0, x_scale="jac", max_nfev=300,
    )
    if not result.success:
        raise RuntimeError(f"Pace estimation failed: {result.message}")
    weights = result.x
    centered = weights[7:] - weights[7:].mean()
    values = {
        "base_seconds": float(weights[0] + weights[7:].mean()),
        "lap_trend": float(weights[1]),
        "compound_offsets": {
            "SOFT": float(weights[2]),
            "MEDIUM": 0.0,
            "HARD": float(weights[3]),
        },
        "wear_rates": dict(zip(COMPOUNDS, map(float, weights[4:7]))),
        "driver_offsets": dict(zip(map(str, drivers), map(float, centered))),
    }
    return values, pd.Series(matrix @ weights - target, index=train.index)


def predict_pace(laps: pd.DataFrame, values: dict) -> pd.Series:
    return (
        values["base_seconds"]
        + values["lap_trend"] * (laps["lap_number"] - 1)
        + laps["compound"].map(values["compound_offsets"])
        + laps["compound"].map(values["wear_rates"]) * laps["tyre_age_laps"]
        + laps["driver_number"].astype(str)
        .map(values["driver_offsets"]).fillna(0)
    )


def robust_scale(values: pd.Series | list) -> float:
    values = np.asarray(values, dtype=float)
    return float(1.4826 * np.median(np.abs(values - np.median(values))))


def estimate_wear_noise(train: pd.DataFrame, residual: pd.Series) -> float:
    slopes = []
    for _, group in train.assign(residual=residual).groupby(
        ["driver_number", "stint_number"]
    ):
        if len(group) >= 8 and group["tyre_age_laps"].nunique() >= 8:
            slopes.append(np.polyfit(
                group["tyre_age_laps"], group["residual"], 1,
            )[0])
    if len(slopes) < 2:
        raise ValueError("Too few long stints for wear-variation estimation.")
    return robust_scale(slopes)


def phase_adjusted(
    laps: pd.DataFrame, green: pd.Series, factors: dict[str, float],
) -> pd.Series:
    # For partial phases, use a time-weighted inverse-speed approximation.
    sc, vsc = laps["sc_fraction"], laps["vsc_fraction"]
    return green / (1 - sc - vsc + sc / factors["SC"] + vsc / factors["VSC"])


def calibrate_phase(
    laps: pd.DataFrame, green: pd.Series,
) -> tuple[dict[str, float], dict[str, int]]:
    factors, counts = {"GREEN": 1.0}, {}
    for phase in ("SC", "VSC"):
        valid = (
            laps[f"{phase.lower()}_fraction"].ge(0.95)
            & laps["lap_duration"].gt(0) & green.notna()
            & ~laps["is_pit_in_lap"].eq(True)
            & laps["is_pit_out_lap"].eq(False)
        )
        ratio = laps.loc[valid, "lap_duration"] / green.loc[valid]
        if ratio.empty:
            raise ValueError(f"No full {phase} non-pit laps for calibration.")
        factors[phase] = max(1.0, float(ratio.median()))
        counts[phase] = len(ratio)
    return factors, counts


def pit_samples(
    race: dict[str, pd.DataFrame], laps: pd.DataFrame,
    predicted: pd.Series,
) -> pd.DataFrame:
    """Estimate the extra time across matched in/out laps with tire changes."""
    lookup = laps.assign(predicted=predicted).set_index(
        ["driver_number", "lap_number"]
    )
    samples = []
    for pit in race["pits"].itertuples(index=False):
        keys = [(pit.driver_number, pit.lap_number),
                (pit.driver_number, pit.lap_number + 1)]
        if not all(key in lookup.index for key in keys):
            continue
        before, after = lookup.loc[keys[0]], lookup.loc[keys[1]]
        if (pd.isna(before["stint_number"]) or pd.isna(after["stint_number"])
                or before["stint_number"] == after["stint_number"]
                or pd.isna(after["is_pit_out_lap"])
                or not bool(after["is_pit_out_lap"])):
            continue
        pair = lookup.loc[keys]
        if pair[["lap_duration", "predicted"]].isna().any(axis=None):
            continue
        phase = "GREEN"
        for period in race["neutralizations"].itertuples(index=False):
            if period.date_start <= pit.date < period.date_end:
                phase = period.phase
                break
        if phase == "GREEN" and (
            pair["yellow_overlap"].any()
            or pair[["sc_fraction", "vsc_fraction"]].gt(0).any(axis=None)
        ):
            continue
        samples.append({
            "driver_number": pit.driver_number,
            "lap_number": pit.lap_number,
            "phase": phase,
            "lane_duration": pit.lane_duration,
            "observed_pair": float(pair["lap_duration"].sum()),
            "predicted_pair": float(pair["predicted"].sum()),
            "extra_seconds": float(
                pair["lap_duration"].sum() - pair["predicted"].sum()
            ),
        })
    return pd.DataFrame(samples)


def metrics(observed: pd.Series, predicted: pd.Series) -> dict:
    error = predicted - observed
    return {
        "count": len(error),
        "mae_seconds": float(error.abs().mean()),
        "rmse_seconds": float(np.sqrt(np.mean(error ** 2))),
        "bias_seconds": float(error.mean()),
        "median_absolute_error_seconds": float(error.abs().median()),
    }


def causal_offsets(
    laps: pd.DataFrame, predicted: pd.Series,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Calibrate a driver baseline from the first five clean completed laps."""
    offsets = pd.Series(0.0, index=laps.index)
    available = pd.Series(False, index=laps.index)
    constant = pd.Series(np.nan, index=laps.index)
    for _, rows in laps.groupby("driver_number"):
        warmup = rows.loc[rows["clean_pace"]].sort_values("lap_number").head(
            WARMUP_LAPS
        )
        if len(warmup) != WARMUP_LAPS:
            continue
        correction = (
            warmup["lap_duration"] - predicted.loc[warmup.index]
        ).median()
        later = rows.loc[rows["lap_number"].gt(warmup["lap_number"].max())]
        offsets.loc[later.index] = correction
        available.loc[later.index] = True
        constant.loc[later.index] = warmup["lap_duration"].median()
    return offsets, available, constant


def validation_replay(
    laps: pd.DataFrame, predicted: pd.Series, model: RaceModel,
    pit_pairs: pd.DataFrame,
) -> pd.DataFrame:
    """Replay recorded tire stints and stops, with full-race accounting."""
    replay = laps.assign(predicted=predicted)
    replay["raw_prediction"] = replay["predicted"]
    replay.loc[replay["lap_number"].eq(1), "raw_prediction"] += (
        model.start_penalty
    )
    pit_phase = pit_pairs.set_index(["driver_number", "lap_number"])["phase"]
    pit_rows = replay["is_pit_in_lap"].eq(True)
    keys = pd.MultiIndex.from_frame(
        replay.loc[pit_rows, ["driver_number", "lap_number"]]
    )
    losses = pit_phase.reindex(keys).map(model.pit_losses).to_numpy()
    replay.loc[pit_rows, "raw_prediction"] += losses
    offsets, _, _ = causal_offsets(replay, replay["predicted"])
    replay["causal_prediction"] = replay["raw_prediction"] + offsets
    complete = []
    for _, rows in replay.groupby("driver_number"):
        rows = rows.sort_values("lap_number")
        valid = (
            rows["lap_number"].tolist() == list(range(1, model.race_laps + 1))
            and rows[["lap_duration", "raw_prediction"]].notna().all(axis=None)
        )
        if valid:
            complete.append(rows)
    if not complete:
        raise ValueError("No complete validation race trajectories.")
    return pd.concat(complete, ignore_index=True)


def plot_calibration(
    model: RaceModel, train: pd.DataFrame, valid: pd.DataFrame,
    pit_train: pd.DataFrame, pit_valid: pd.DataFrame,
    replay: pd.DataFrame, figures: Path,
) -> None:
    figures.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.9), layout="constrained")
    for compound in COMPOUNDS:
        maximum = train.loc[
            train["compound"].eq(compound), "tyre_age_laps"
        ].max()
        age = np.arange(int(maximum) + 1)
        axes[0].plot(
            age, model.compound_offsets[compound]
            + model.wear_rates[compound] * age,
            color=COLORS[compound], label=compound.title(), linewidth=2,
        )
    axes[0].set(
        title="A. Fitted compound and wear terms",
        xlabel="Tire age (laps)", ylabel="Seconds relative to fresh medium",
    )
    axes[0].legend(frameon=False)
    valid_green = valid.loc[valid["clean_pace"]]
    axes[1].scatter(
        valid_green["lap_duration"], valid_green["predicted"],
        s=10, alpha=0.35, color="#315b86",
    )
    lo = min(valid_green["lap_duration"].min(), valid_green["predicted"].min())
    hi = max(valid_green["lap_duration"].max(), valid_green["predicted"].max())
    axes[1].plot([lo, hi], [lo, hi], "--", color="#666666", linewidth=1)
    axes[1].set(
        title="B. 2024 zero-shot validation",
        xlabel="Observed lap time (s)", ylabel="Predicted lap time (s)",
    )
    later = valid_green.loc[valid_green["causal_available"]]
    scores = [
        (later["predicted"] - later["lap_duration"]).abs().mean(),
        (later["early_constant"] - later["lap_duration"]).abs().mean(),
        (later["predicted"] + later["causal_offset"]
         - later["lap_duration"]).abs().mean(),
    ]
    bars = axes[2].bar(
        ["Zero-shot", "Early\nmedian", "Pace model\n+ offset"], scores,
        color=["#608eaf", "#9a9a9a", "#315b86"], width=0.67,
    )
    axes[2].bar_label(bars, fmt="%.2f", padding=4)
    axes[2].margins(y=0.18)
    axes[2].set(title="C. Validation after five clean laps", ylabel="MAE (s)")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.2)
    fig.suptitle("Singapore lap-pace model | fit on 2023", fontsize=16)
    fig.savefig(figures / "pace_calibration.png", dpi=165, facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for index, phase in enumerate(PHASES):
        samples = pit_train.loc[pit_train["phase"].eq(phase), "extra_seconds"]
        jitter = np.linspace(-0.12, 0.12, len(samples))
        axes[0].scatter(
            index + jitter, samples, s=26, color="#315b86",
            label="2023 pit pair" if index == 0 else None,
        )
        axes[0].hlines(model.pit_losses[phase], index - 0.27, index + 0.27,
                      color="#b83936", linewidth=2,
                      label="Fitted median" if index == 0 else None)
    axes[0].set_xticks(range(3), PHASES)
    axes[0].set(title="A. Training in/out-lap excess by phase",
                ylabel="Incremental time estimate (s)")
    green_validation = pit_valid["extra_seconds"]
    axes[0].scatter(np.full(len(green_validation), 0.31), green_validation,
                    s=20, marker="x", color="#888888",
                    label="2024 pair with offset")
    axes[0].legend(frameon=False)

    totals = replay.groupby("driver_number")[
        ["lap_duration", "raw_prediction", "causal_prediction"]
    ].sum()
    x = np.arange(len(totals))
    axes[1].bar(x - 0.18, totals["raw_prediction"] - totals["lap_duration"],
                width=0.36, label="Zero-shot", color="#608eaf")
    axes[1].bar(x + 0.18, totals["causal_prediction"] - totals["lap_duration"],
                width=0.36, label="Early-lap offset", color="#b9a16e")
    axes[1].set_xticks(x, totals.index, fontsize=8)
    axes[1].axhline(0, color="#333333", linewidth=0.8)
    axes[1].set(
        title="B. 2024 recorded-strategy replay", xlabel="Driver number",
        ylabel="Predicted minus observed race time (s)",
    )
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    fig.suptitle("Pit-loss calibration and held-out race replay", fontsize=16)
    fig.savefig(figures / "pit_and_replay.png", dpi=165, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path,
                        default=DATA_STAGE / "output" / "circuit_comparison")
    parser.add_argument(
        "--artifacts-dir", type=Path, default=STAGE / "artifacts",
    )
    parser.add_argument("--figures-dir", type=Path, default=STAGE / "figures")
    parser.add_argument("--output-dir", type=Path, default=STAGE / "output")
    args = parser.parse_args()
    training = load_race("train", args.data_dir)
    validation = load_race("validation", args.data_dir)
    train = annotate_laps(training)
    valid = annotate_laps(validation)
    clean = train.loc[train["clean_pace"]]
    values, residual = fit_pace(clean)
    train_green = predict_pace(train, values)
    factors, phase_counts = calibrate_phase(train, train_green)
    train_phase = phase_adjusted(train, train_green, factors)
    first = train.loc[
        train["lap_number"].eq(1) & train_green.notna()
        & train["lap_duration"].gt(0)
        & ~train["overlaps_neutralization"].eq(True)
    ]
    start_penalty = max(0.0, float(
        (first["lap_duration"] - train_green.loc[first.index]).median()
    ))
    pit_train = pit_samples(training, train, train_phase)
    pit_losses = pit_train.groupby("phase")["extra_seconds"].median().to_dict()
    if set(pit_losses) != set(PHASES) or min(pit_losses.values()) <= 0:
        raise ValueError(
            f"Incomplete or nonpositive pit estimates: {pit_losses}"
        )
    pit_noise = {
        phase: robust_scale(group["extra_seconds"])
        for phase, group in pit_train.groupby("phase")
    }
    model = RaceModel(
        race_laps=int(
            train.loc[train["lap_duration"].gt(0), "lap_number"].max()
        ),
        **values,
        pace_noise=robust_scale(residual),
        wear_noise=estimate_wear_noise(clean, residual),
        start_penalty=start_penalty,
        phase_multipliers=factors, pit_losses=pit_losses,
        pit_noise=pit_noise,
    )
    valid_green = predict_pace(valid, values)
    valid["predicted"] = valid_green
    valid_phase = phase_adjusted(valid, valid_green, factors)
    offsets, available, constant = causal_offsets(valid, valid_green)
    valid["causal_offset"] = offsets
    valid["causal_available"] = available
    valid["early_constant"] = constant
    valid_clean = valid.loc[valid["clean_pace"]]
    future = valid_clean.loc[valid_clean["causal_available"]]
    pit_valid_raw = pit_samples(validation, valid, valid_phase)
    pit_valid = pit_samples(validation, valid, valid_phase + offsets)
    replay = validation_replay(valid, valid_phase, model, pit_valid_raw)
    totals = replay.groupby("driver_number")[
        ["lap_duration", "raw_prediction", "causal_prediction"]
    ].sum()
    report = {
        "train_pace": metrics(
            clean["lap_duration"], train_green.loc[clean.index],
        ),
        "validation_zero_shot": metrics(
            valid_clean["lap_duration"], valid_clean["predicted"],
        ),
        "validation_later_laps_zero_shot": metrics(
            future["lap_duration"], future["predicted"],
        ),
        "validation_later_laps_causal_offset": metrics(
            future["lap_duration"],
            future["predicted"] + future["causal_offset"],
        ),
        "validation_later_laps_early_median": metrics(
            future["lap_duration"], future["early_constant"],
        ),
        "phase_sample_counts": phase_counts,
        "pit_sample_counts": pit_train["phase"].value_counts().to_dict(),
        "validation_green_pit_pair_count": len(pit_valid),
        "validation_pit_pairs_zero_shot": metrics(
            pit_valid_raw["extra_seconds"],
            pd.Series(model.pit_losses["GREEN"], index=pit_valid_raw.index),
        ),
        "validation_pit_pairs_causal_offset": metrics(
            pit_valid["extra_seconds"],
            pd.Series(model.pit_losses["GREEN"], index=pit_valid.index),
        ),
        "validation_race_zero_shot": metrics(
            totals["lap_duration"], totals["raw_prediction"],
        ),
        "validation_race_causal_offset": metrics(
            totals["lap_duration"], totals["causal_prediction"],
        ),
        "clean_train_compound_counts": (
            clean["compound"].value_counts().to_dict()
        ),
    }
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "training_session_key": int(train["session_key"].iloc[0]),
        "parameters": asdict(model),
    }
    (args.artifacts_dir / "model.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8", newline="\r\n",
    )
    (args.artifacts_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    pit_train.to_csv(args.output_dir / "training_pit_pairs.csv", index=False)
    pit_valid.to_csv(args.output_dir / "validation_pit_pairs.csv", index=False)
    replay.to_csv(args.output_dir / "validation_replays.csv", index=False)
    plot_calibration(
        model, clean, valid, pit_train, pit_valid, replay, args.figures_dir,
    )
    print(json.dumps(payload, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
