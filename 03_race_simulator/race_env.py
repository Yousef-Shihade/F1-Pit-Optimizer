"""Gymnasium environment for a finite-horizon, single-car race."""

from collections import deque
from dataclasses import dataclass
from typing import Iterable

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from race_model import COMPOUNDS, PHASES, RaceModel, feasible_actions


STAY_OUT = 0


@dataclass(frozen=True)
class RaceScenario:
    """Exogenous lap-indexed conditions, shared across compared strategies."""

    phases: np.ndarray
    wear_deltas: np.ndarray
    lap_noise: np.ndarray
    pit_noise: np.ndarray

    def __post_init__(self) -> None:
        for name in ("phases", "wear_deltas", "lap_noise", "pit_noise"):
            original = np.asarray(getattr(self, name))
            if original.ndim != 1 or not np.isfinite(original).all():
                raise ValueError(f"Invalid scenario array: {name}")
            if name == "phases":
                if not np.isin(original, range(len(PHASES))).all():
                    raise ValueError("A scenario contains an unknown phase.")
                array = original.astype(np.int64, copy=True)
            else:
                array = original.astype(float, copy=True)
            array.flags.writeable = False
            object.__setattr__(self, name, array)
        if len(self.wear_deltas) != len(COMPOUNDS):
            raise ValueError("Provide one wear deviation per compound.")
        if len(self.phases) != len(self.lap_noise) or (
            len(self.phases) != len(self.pit_noise)
        ):
            raise ValueError("Lap-indexed scenario arrays must align.")


def make_scenario(
    model: RaceModel,
    rng: np.random.Generator,
    phase_windows: Iterable[tuple[int, int, str]] = (),
    stochastic: bool = True,
) -> RaceScenario:
    """Create a reproducible scenario with optional inclusive lap windows."""
    phases = np.zeros(model.race_laps, dtype=np.int64)
    for first, last, phase in phase_windows:
        if not 1 <= first <= last <= model.race_laps or phase not in (
            "SC", "VSC",
        ):
            raise ValueError(f"Invalid phase window: {(first, last, phase)}")
        if phases[first - 1:last].any():
            raise ValueError("Phase windows must be disjoint.")
        phases[first - 1:last] = PHASES.index(phase)
    if stochastic:
        wear = rng.normal(0.0, model.wear_noise, len(COMPOUNDS))
        lap_noise = rng.normal(0.0, model.pace_noise, model.race_laps)
        pit_noise = rng.standard_normal(model.race_laps)
    else:
        wear = np.zeros(len(COMPOUNDS))
        lap_noise = np.zeros(model.race_laps)
        pit_noise = np.zeros(model.race_laps)
    return RaceScenario(phases, wear, lap_noise, pit_noise)


class RaceEnv(gym.Env):
    """Choose to stay out or install a dry compound at the next lap end."""

    metadata = {"render_modes": []}

    def __init__(
        self, model: RaceModel, include_pace: bool = False,
        tyre_sets: tuple[int, int, int] = (2, 2, 2),
    ) -> None:
        super().__init__()
        counts = np.asarray(tyre_sets)
        if (counts.shape != (len(COMPOUNDS),)
                or not np.issubdtype(counts.dtype, np.integer)
                or (counts < 0).any() or counts.sum() > 13
                or np.count_nonzero(counts) < 2):
            raise ValueError(
                "Provide available sets of at least two compounds."
            )
        self.model = model
        self.include_pace = include_pace
        self.tyre_sets = counts.astype(np.int64)
        self.action_space = spaces.Discrete(4)
        observation = {
            "laps_remaining": spaces.Discrete(model.race_laps + 1),
            "compound": spaces.Discrete(len(COMPOUNDS)),
            "tyre_age": spaces.Discrete(model.race_laps + 1),
            "inventory": spaces.MultiDiscrete(self.tyre_sets + 1),
            "compounds_used": spaces.MultiBinary(len(COMPOUNDS)),
            "track_phase": spaces.Discrete(len(PHASES)),
        }
        if include_pace:
            observation["recent_pace_residual"] = spaces.Box(
                -20.0, 20.0, shape=(1,), dtype=np.float32,
            )
            observation["pace_available"] = spaces.Discrete(2)
        self.observation_space = spaces.Dict(observation)
        self._terminated = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        self.scenario = options.get("scenario")
        if self.scenario is None:
            self.scenario = make_scenario(
                self.model, self.np_random, options.get("phase_windows", ()),
                options.get("stochastic", True),
            )
        if (not isinstance(self.scenario, RaceScenario)
                or len(self.scenario.phases) != self.model.race_laps):
            raise ValueError(
                "Scenario must match the configured race distance."
            )
        starting = options.get("starting_compound", "MEDIUM")
        self._compound = COMPOUNDS.index(starting)
        self._inventory = self.tyre_sets.copy()
        if self._inventory[self._compound] < 1:
            raise ValueError(f"No starting set of {starting} is available.")
        self._inventory[self._compound] -= 1
        self._used = np.zeros(3, dtype=np.int8)
        self._used[self._compound] = 1
        self._lap = 1
        self._age = 0
        self._elapsed = 0.0
        self._recent_pace = deque(maxlen=3)
        self._terminated = False
        return self._observation(), self._info()

    def action_mask(self) -> np.ndarray:
        """Return legal end-of-lap choices, enforcing a legal dry finish."""
        mask = np.zeros(4, dtype=np.int8)
        if self._terminated:
            return mask
        remaining = self.model.race_laps - self._lap + 1
        used_mask = sum(int(used) << i for i, used in enumerate(self._used))
        legal = feasible_actions(remaining, tuple(self._inventory), used_mask)
        mask[list(legal)] = 1
        return mask

    def _observation(self) -> dict:
        phase_index = min(self._lap - 1, self.model.race_laps - 1)
        observation = {
            "laps_remaining": max(0, self.model.race_laps - self._lap + 1),
            "compound": self._compound,
            "tyre_age": self._age,
            "inventory": self._inventory.copy(),
            "compounds_used": self._used.copy(),
            "track_phase": int(self.scenario.phases[phase_index]),
        }
        if self.include_pace:
            average = np.mean(self._recent_pace) if self._recent_pace else 0.0
            observation["recent_pace_residual"] = np.array(
                [np.clip(average, -20.0, 20.0)], dtype=np.float32,
            )
            observation["pace_available"] = int(bool(self._recent_pace))
        return observation

    def _info(self) -> dict:
        return {
            "elapsed_seconds": self._elapsed,
            "action_mask": self.action_mask(),
        }

    def step(self, action):
        if self._terminated:
            raise RuntimeError("Reset before advancing a completed race.")
        if not self.action_space.contains(action) or not (
            self.action_mask()[action]
        ):
            raise ValueError(f"Illegal action {action} on lap {self._lap}.")
        lap_index = self._lap - 1
        phase = PHASES[self.scenario.phases[lap_index]]
        compound = COMPOUNDS[self._compound]
        nominal = self.model.green_pace(self._lap, compound, self._age)
        actual = self.model.green_pace(
            self._lap, compound, self._age,
            wear_delta=self.scenario.wear_deltas[self._compound],
        )
        start_loss = self.model.start_penalty if self._lap == 1 else 0.0
        lap_seconds = max(
            1.0, (actual + self.scenario.lap_noise[lap_index])
            * self.model.phase_multipliers[phase] + start_loss,
        )
        pit_loss = 0.0
        if action == STAY_OUT:
            self._age += 1
            if phase == "GREEN":
                self._recent_pace.append(lap_seconds - start_loss - nominal)
        else:
            pit_loss = max(
                0.0, self.model.pit_losses[phase]
                + self.scenario.pit_noise[lap_index]
                * self.model.pit_noise[phase],
            )
            self._compound = action - 1
            self._inventory[self._compound] -= 1
            self._used[self._compound] = 1
            self._age = 0
            self._recent_pace.clear()
        elapsed_step = lap_seconds + pit_loss
        self._elapsed += elapsed_step
        self._lap += 1
        self._terminated = self._lap > self.model.race_laps
        info = self._info()
        info.update({"lap_seconds": lap_seconds, "pit_loss_seconds": pit_loss})
        return (
            self._observation(), -elapsed_step, self._terminated, False, info,
        )
