"""Deterministic optimization and observation-based pit-strategy policies."""

from dataclasses import dataclass
from functools import cache
from pathlib import Path
import sys
from typing import NamedTuple

import numpy as np

SIMULATOR = Path(__file__).resolve().parents[1] / "03_race_simulator"
if str(SIMULATOR) not in sys.path:
    sys.path.insert(0, str(SIMULATOR))

from race_env import RaceScenario
from race_model import COMPOUNDS, PHASES, RaceModel, feasible_actions
from scenario_protocol import ScenarioCase


class PlanningState(NamedTuple):
    lap: int
    compound: int
    age: int
    inventory: tuple[int, ...]
    used_mask: int


def initial_state(
    starting_compound: str = "MEDIUM",
    tyre_sets: tuple[int, ...] = (2, 2, 2),
) -> PlanningState:
    compound = COMPOUNDS.index(starting_compound)
    stock = list(tyre_sets)
    stock[compound] -= 1
    return PlanningState(0, compound, 0, tuple(stock), 1 << compound)


def observation_state(observation: dict, horizon: int) -> PlanningState:
    return PlanningState(
        horizon - int(observation["laps_remaining"]),
        int(observation["compound"]), int(observation["tyre_age"]),
        tuple(map(int, observation["inventory"])),
        sum(int(used) << i for i, used in enumerate(
            observation["compounds_used"]
        )),
    )


def advance(state: PlanningState, action: int) -> PlanningState:
    if action == 0:
        return state._replace(lap=state.lap + 1, age=state.age + 1)
    compound = action - 1
    inventory = list(state.inventory)
    inventory[compound] -= 1
    return PlanningState(
        state.lap + 1, compound, 0, tuple(inventory),
        state.used_mask | (1 << compound),
    )


@dataclass(frozen=True)
class Costs:
    """Per-lap additive cost, decomposed into fresh pace and tire age."""

    base: np.ndarray
    wear: np.ndarray
    pit: np.ndarray

    def __post_init__(self) -> None:
        for name in ("base", "wear", "pit"):
            array = np.array(getattr(self, name), dtype=float, copy=True)
            if not np.isfinite(array).all():
                raise ValueError(f"Nonfinite planning cost: {name}")
            array.flags.writeable = False
            object.__setattr__(self, name, array)
        if (
            self.base.shape != self.wear.shape
            or self.base.ndim != 2
            or self.base.shape[1] != 3
            or self.pit.shape != (len(self.base),)
            or (self.wear < 0).any() or (self.pit < 0).any()
            or (self.base < 1).any()
        ):
            raise ValueError("Invalid additive planning costs.")


def nominal_base(model: RaceModel) -> np.ndarray:
    return (
        model.base_seconds
        + model.lap_trend * np.arange(model.race_laps)[:, None]
        + np.array([model.compound_offsets[c] for c in COMPOUNDS])
    )


def deterministic_costs(model: RaceModel, scenario: RaceScenario) -> Costs:
    phases = scenario.phases
    multipliers = np.array([model.phase_multipliers[p] for p in PHASES])[phases]
    base = (nominal_base(model) + scenario.lap_noise[:, None]) * (
        multipliers[:, None]
    )
    base[0] += model.start_penalty
    wear = np.maximum(
        0, np.array([model.wear_rates[c] for c in COMPOUNDS])
        + scenario.wear_deltas,
    )
    pit_loss = np.array([model.pit_losses[p] for p in PHASES])[phases]
    pit_noise = np.array([model.pit_noise[p] for p in PHASES])[phases]
    return Costs(
        base, multipliers[:, None] * wear,
        np.maximum(0, pit_loss + pit_noise * scenario.pit_noise),
    )


@dataclass
class PlanningPrior:
    costs: Costs
    average_multiplier: np.ndarray
    average_wear: np.ndarray
    wear_variance: np.ndarray
    phase_pit_loss: np.ndarray


def fit_prior(model: RaceModel, development: list[ScenarioCase]) -> PlanningPrior:
    """Marginal expected costs fitted solely on development scenarios."""
    if not development or any(case.split != "train" for case in development):
        raise ValueError("Planning priors require a nonempty training cohort.")
    scenarios = [case.scenario for case in development]
    costs = [deterministic_costs(model, scenario) for scenario in scenarios]
    phases = np.stack([scenario.phases for scenario in scenarios])
    multipliers = np.array([model.phase_multipliers[p] for p in PHASES])
    wear = np.maximum(
        0, np.array([model.wear_rates[c] for c in COMPOUNDS])
        + np.stack([scenario.wear_deltas for scenario in scenarios]),
    )
    pit = np.stack([cost.pit for cost in costs])
    expected = Costs(
        np.stack([cost.base for cost in costs]).mean(axis=0),
        np.stack([cost.wear for cost in costs]).mean(axis=0),
        pit.mean(axis=0),
    )
    phase_pit_loss = np.array([
        pit[phases == index].mean() if (phases == index).any()
        else model.pit_losses[phase] for index, phase in enumerate(PHASES)
    ])
    return PlanningPrior(
        expected, multipliers[phases].mean(axis=0), wear.mean(axis=0),
        wear.var(axis=0), phase_pit_loss,
    )


class ExactPlanner:
    """Memoized Bellman recursion for known additive finite-horizon costs."""

    def __init__(self, costs: Costs) -> None:
        self.costs = costs
        self.horizon = len(costs.pit)
        # Lists avoid NumPy scalar overhead in the inner Bellman loop.
        self._base = costs.base.tolist()
        self._wear = costs.wear.tolist()
        self._pit = costs.pit.tolist()
        self._solve = cache(self._bellman)

    def _bellman(self, state: PlanningState) -> tuple[float, int]:
        if state.lap == self.horizon:
            return (0.0 if state.used_mask.bit_count() >= 2 else float("inf"),
                    -1)
        legal = feasible_actions(
            self.horizon - state.lap, state.inventory, state.used_mask,
        )
        current = (
            self._base[state.lap][state.compound]
            + self._wear[state.lap][state.compound] * state.age
        )
        best = float("inf")
        action = -1
        for candidate in legal:
            future, _ = self._solve(advance(state, candidate))
            total = current + future + (
                self._pit[state.lap] if candidate else 0
            )
            if total < best:
                best, action = total, candidate
        return best, action

    def value(self, state: PlanningState) -> float:
        return self._solve(state)[0]

    def schedule(self, state: PlanningState) -> tuple[int, ...]:
        actions = []
        while state.lap < self.horizon:
            _, action = self._solve(state)
            if action < 0:
                raise ValueError("No legal plan from this state.")
            actions.append(action)
            state = advance(state, action)
        return tuple(actions)


class FixedSchedule:
    """Open-loop policy committed to a complete, legal schedule before reset."""

    def __init__(self, actions: tuple[int, ...]) -> None:
        self.actions = actions

    def choose(self, observation: dict, action_mask: np.ndarray) -> int:
        action = self.actions[len(self.actions) - observation["laps_remaining"]]
        if not action_mask[action]:
            raise ValueError("The fixed schedule does not match race inventory.")
        return action


class RollingPlanner:
    """Replan from public observations using training-derived future costs."""

    def __init__(self, model: RaceModel, prior: PlanningPrior) -> None:
        self.model = model
        self.prior = prior
        self._default = ExactPlanner(prior.costs)
        self._variants = {}
        self._grids = [
            np.unique(np.maximum(
                0, mean + np.arange(-2, 3) * model.wear_noise / 2,
            ))
            for mean in prior.average_wear
        ]

    def _forecast(
        self, state: PlanningState, observation: dict,
    ) -> ExactPlanner:
        if not observation.get("pace_available", 0):
            return self._default
        compound = state.compound
        age = max(1, state.age - 2)
        prior_mean = self.prior.average_wear[compound]
        prior_var = self.prior.wear_variance[compound]
        nominal_rate = self.model.wear_rates[COMPOUNDS[compound]]
        residual = float(observation["recent_pace_residual"][0])
        denominator = age ** 2 * prior_var + self.model.pace_noise ** 2
        if denominator == 0:
            return self._default
        estimate = prior_mean + (
            age * prior_var / denominator
            * (residual - (prior_mean - nominal_rate) * age)
        )
        grid = self._grids[compound]
        rate = float(grid[np.argmin(np.abs(grid - estimate))])
        if np.isclose(rate, prior_mean):
            return self._default
        key = (compound, rate)
        if key not in self._variants:
            wear = self.prior.costs.wear.copy()
            wear[:, compound] = self.prior.average_multiplier * rate
            self._variants[key] = ExactPlanner(
                Costs(self.prior.costs.base, wear, self.prior.costs.pit)
            )
        return self._variants[key]

    def choose(self, observation: dict, action_mask: np.ndarray) -> int:
        state = observation_state(observation, self.model.race_laps)
        planner = self._forecast(state, observation)
        pit_cost = self.prior.phase_pit_loss[observation["track_phase"]]
        # The current lap's running time is shared by all choices.
        legal = np.flatnonzero(action_mask)
        return min(
            map(int, legal),
            key=lambda action: (
                (pit_cost if action else 0)
                + planner.value(advance(state, action))
            ),
        )
