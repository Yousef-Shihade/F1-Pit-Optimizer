"""Masked tabular Q-learning for the finite-horizon pit strategy problem."""

from dataclasses import dataclass
from functools import cache
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT / "03_race_simulator", ROOT / "04_baselines"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from race_model import COMPOUNDS, PHASES, RaceModel, feasible_actions
from strategies import (
    ExactPlanner, PlanningPrior, PlanningState, advance, nominal_base,
)


@dataclass(frozen=True)
class Encoder:
    """Discrete public-information state, with optional pace categories."""

    include_pace: bool
    age_width: int = 3

    def key(self, observation: dict) -> tuple[int, ...]:
        age = int(observation["tyre_age"])
        age_bin = (age - 1) // self.age_width + 1 if age else 0
        pace = 0
        if self.include_pace and observation["pace_available"]:
            residual = float(observation["recent_pace_residual"][0])
            pace = 1 + int(residual >= -0.35) + int(residual >= 0.35)
            pace += int(residual >= 1.0)
        return (
            int(observation["laps_remaining"]),
            int(observation["compound"]), age_bin,
            *map(int, observation["inventory"]),
            sum(int(used) << i for i, used in enumerate(
                observation["compounds_used"]
            )), int(observation["track_phase"]), pace,
        )

    def representative(self, key: tuple[int, ...],
                       horizon: int) -> PlanningState:
        remaining, compound, age_bin, soft, medium, hard, used, _, _ = key
        lap = horizon - remaining
        # With no stops, tire age is exactly the number of completed laps.
        if soft + medium + hard == 5:
            age = lap
        elif age_bin == 0:
            age = 0
        else:
            age = min(
                lap, (age_bin - 1) * self.age_width + 1 + self.age_width // 2,
            )
        return PlanningState(lap, compound, age, (soft, medium, hard), used)


class ModelInitializer:
    """Training-only cost prior and policy-invariant reward transformation."""

    def __init__(self, model: RaceModel, prior: PlanningPrior) -> None:
        self.model = model
        self.prior = prior
        self.planner = ExactPlanner(prior.costs)
        self.reference = nominal_base(model)[:, COMPOUNDS.index("MEDIUM")]
        self.multipliers = tuple(model.phase_multipliers[p] for p in PHASES)
        self.reference_expected = prior.costs.base[:, COMPOUNDS.index("MEDIUM")]
        self.offsets = tuple(model.compound_offsets[c] for c in COMPOUNDS)

    @cache
    def initial_values(self, encoder: Encoder,
                       key: tuple[int, ...]) -> tuple[float, ...]:
        state = encoder.representative(key, self.model.race_laps)
        phase = key[7]
        values = [0.0] * 4
        running_excess = self.multipliers[phase] * (
            self.offsets[state.compound]
            + self.prior.average_wear[state.compound] * state.age
        )
        common = (self.planner.value(state)
                  - self.reference_expected[state.lap] - running_excess)
        for action in feasible_actions(key[0], state.inventory, state.used_mask):
            values[action] = common - self.planner.value(advance(state, action))
            if action:
                values[action] -= self.prior.phase_pit_loss[phase]
        return tuple(values)

    def shaped_reward(self, state: PlanningState, phase: int, reward: float,
                      action: int) -> float:
        # The phase-specific fresh-medium reference is exogenous. The
        # difference in exact prior values telescopes over a legal episode.
        reference = self.reference[state.lap] * self.multipliers[phase]
        if state.lap == 0:
            reference += self.model.start_penalty
        return float(
            reward + reference - self.reference_expected[state.lap]
            + self.planner.value(state) - self.planner.value(advance(state, action))
        )


class QAgent:
    """Sparse Q table with masked epsilon-greedy exploration and TD updates."""

    def __init__(self, encoder: Encoder,
                 initializer: ModelInitializer | None = None,
                 learning_rate: float = 0.10) -> None:
        self.encoder = encoder
        self.initializer = initializer
        self.learning_rate = learning_rate
        self.values: dict[tuple[int, ...], list[float]] = {}
        self.visits: dict[tuple[int, ...], list[int]] = {}

    def initial(self, key: tuple[int, ...]) -> tuple[float, ...]:
        if self.initializer is None:
            return (0.0,) * 4
        return self.initializer.initial_values(self.encoder, key)

    def row(self, key: tuple[int, ...]) -> list[float] | tuple[float, ...]:
        values = self.values.get(key)
        return self.initial(key) if values is None else values

    @staticmethod
    def legal(mask: np.ndarray) -> tuple[int, ...]:
        return tuple(action for action in range(4) if mask[action])

    def choose(self, observation: dict, action_mask: np.ndarray) -> int:
        legal = self.legal(action_mask)
        values = self.row(self.encoder.key(observation))
        return max(legal, key=values.__getitem__)

    def explore(self, key: tuple[int, ...], legal: tuple[int, ...],
                epsilon: float, rng: np.random.Generator) -> int:
        if rng.random() < epsilon:
            return legal[int(rng.integers(len(legal)))]
        values = self.row(key)
        return max(legal, key=values.__getitem__)

    def update(self, key: tuple[int, ...], action: int, reward: float,
               next_key: tuple[int, ...] | None,
               next_legal: tuple[int, ...]) -> float:
        if key not in self.values:
            self.values[key] = list(self.initial(key))
            self.visits[key] = [0, 0, 0, 0]
        values = self.values[key]
        visits = self.visits[key]
        target = reward
        if next_key is not None:
            future = self.row(next_key)
            target += max(future[a] for a in next_legal)
        error = target - values[action]
        rate = self.learning_rate / (1 + visits[action] / 40) ** 0.5
        values[action] += rate * error
        visits[action] += 1
        return error

    def save(self, path: Path) -> None:
        keys = sorted(self.values)
        np.savez_compressed(
            path, keys=np.asarray(keys, dtype=np.int16).reshape(-1, 9),
            values=np.asarray([self.values[k] for k in keys],
                              dtype=np.float64).reshape(-1, 4),
            visits=np.asarray([self.visits[k] for k in keys],
                              dtype=np.int32).reshape(-1, 4),
            include_pace=self.encoder.include_pace, age_width=self.encoder.age_width,
            learning_rate=self.learning_rate,
        )

    @classmethod
    def load(cls, path: Path, initializer: ModelInitializer | None) -> "QAgent":
        with np.load(path, allow_pickle=False) as data:
            agent = cls(
                Encoder(bool(data["include_pace"]), int(data["age_width"])),
                initializer, float(data["learning_rate"]),
            )
            keys = data["keys"]
            values = data["values"]
            visits = data["visits"]
            if (keys.ndim != 2 or keys.shape[1] != 9
                    or values.shape != (len(keys), 4)
                    or visits.shape != values.shape or not np.isfinite(values).all()
                    or (visits < 0).any()):
                raise ValueError(f"Invalid Q-table artifact: {path}")
            agent.values = {tuple(map(int, k)): v.tolist()
                            for k, v in zip(keys, values, strict=True)}
            agent.visits = {tuple(map(int, k)): v.tolist()
                            for k, v in zip(keys, visits, strict=True)}
            if len(agent.values) != len(keys):
                raise ValueError(f"Duplicate Q-table keys: {path}")
        return agent
