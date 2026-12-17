"""Seeded simulation cohorts used to develop and evaluate policies."""

from dataclasses import dataclass

import numpy as np

from race_env import RaceScenario, make_scenario
from race_model import RaceModel


FAMILIES = ("predictable_wear", "fast_wear", "safety_car")
SPLITS = ("train", "validation", "test")
PROTOCOL_VERSION = 1


@dataclass(frozen=True)
class ScenarioCase:
    family: str
    split: str
    seed: int
    scenario: RaceScenario


def scenario_case(
    model: RaceModel, split: str, family: str, replicate: int,
) -> ScenarioCase:
    """Construct one case without overlap between split seed namespaces."""
    if not 0 <= replicate < 1_000_000:
        raise ValueError("Replicate must be in [0, 1000000).")
    seed = (
        100_000_000 * (SPLITS.index(split) + 1)
        + 1_000_000 * FAMILIES.index(family) + replicate
    )
    rng = np.random.default_rng(seed)
    windows = []
    if family == "safety_car":
        first = int(rng.integers(12, model.race_laps - 10))
        last = first + int(rng.integers(1, 4))
        windows.append((first, last, "SC"))
        if rng.random() < 0.5:
            duration = int(rng.integers(1, 3))
            starts = [
                lap for lap in range(8, model.race_laps - duration)
                if lap + duration < first or lap > last + 1
            ]
            if starts:
                vsc = int(rng.choice(starts))
                windows.append((vsc, vsc + duration - 1, "VSC"))
    template = make_scenario(model, rng, windows)
    if family == "predictable_wear":
        wear = np.zeros(3)
    elif family == "fast_wear":
        wear = model.wear_noise * rng.uniform(0.75, 1.75, size=3)
    else:
        wear = template.wear_deltas
    scenario = RaceScenario(
        template.phases, wear, template.lap_noise, template.pit_noise,
    )
    return ScenarioCase(family, split, seed, scenario)


def scenario_cohort(
    model: RaceModel, split: str, per_family: int,
) -> list[ScenarioCase]:
    if per_family < 1:
        raise ValueError("At least one race per family is required.")
    return [
        scenario_case(model, split, family, index)
        for family in FAMILIES for index in range(per_family)
    ]
