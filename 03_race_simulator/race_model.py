"""Calibrated parameters for the single-car Singapore race simulator."""

from dataclasses import dataclass
import json
from pathlib import Path


COMPOUNDS = ("SOFT", "MEDIUM", "HARD")
PHASES = ("GREEN", "SC", "VSC")
DEFAULT_MODEL = Path(__file__).resolve().parent / "artifacts" / "model.json"


def feasible_actions(
    laps_remaining: int, inventory: tuple[int, ...], used_mask: int,
) -> tuple[int, ...]:
    """Legal lap-end actions for the dry-race inventory and finish rules."""
    if laps_remaining <= 0:
        return ()
    distinct = used_mask.bit_count()
    actions = [0] if distinct >= 2 or laps_remaining > 2 else []
    if laps_remaining > 1:
        actions.extend(
            compound + 1
            for compound, count in enumerate(inventory)
            if count > 0 and (
                distinct >= 2 or laps_remaining > 2
                or not (used_mask & (1 << compound))
            )
        )
    return tuple(actions)


@dataclass(frozen=True)
class RaceModel:
    race_laps: int
    base_seconds: float
    lap_trend: float
    compound_offsets: dict[str, float]
    wear_rates: dict[str, float]
    driver_offsets: dict[str, float]
    pace_noise: float
    wear_noise: float
    start_penalty: float
    phase_multipliers: dict[str, float]
    pit_losses: dict[str, float]
    pit_noise: dict[str, float]

    @classmethod
    def load(cls, path: Path = DEFAULT_MODEL) -> "RaceModel":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(**data["parameters"])

    def green_pace(
        self, lap: int, compound: str, tire_age: int,
        driver_offset: float = 0.0, wear_delta: float = 0.0,
    ) -> float:
        """Predict green-flag seconds before pit loss and race-start loss."""
        wear = max(0.0, self.wear_rates[compound] + wear_delta)
        return (
            self.base_seconds + self.lap_trend * (lap - 1)
            + self.compound_offsets[compound] + wear * tire_age
            + driver_offset
        )
