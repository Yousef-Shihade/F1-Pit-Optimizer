"""Observation equivalence, chronology, initialization and replay checks."""
import unittest

import numpy as np

from history_train import (HistoryLearner, DuelingLearner, HistoryEnv,
                           RaceEnv, RaceModel, scenario_case)
from history_eval import read, DATA, validate
from race_model import PHASES
from strategies import deterministic_costs
from test_final import trajectory


class Observations(unittest.TestCase):
    def test_history(self):
        model = RaceModel.load()
        for family in ("predictable_wear", "safety_car"):
            sc = scenario_case(model, "train", family, 740001).scenario
            base, extended = RaceEnv(model, include_pace=True), HistoryEnv(model)
            a, _ = base.reset(options={"scenario": sc})
            b, _ = extended.reset(options={"scenario": sc})
            history = []
            for lap in range(1, 63):
                self.assertTrue(extended.observation_space.contains(b))
                for key in a:
                    np.testing.assert_array_equal(a[key], b[key])
                recent = history[-9:]
                trend = np.mean(recent[-3:]) - np.mean(recent[:-3]) if len(recent) > 3 else 0
                expected = [np.mean(recent) / 2 if recent else 0, trend / 2,
                            np.std(recent) if recent else 0, len(recent) / 9]
                np.testing.assert_allclose(b["history"], expected, atol=1e-6)
                action = int(lap == 28)
                a, r, *_ = base.step(action)
                b, reward, _, _, info = extended.step(action)
                self.assertEqual(r, reward)
                if action:
                    history.clear()
                elif PHASES[sc.phases[lap - 1]] == "GREEN":
                    age = lap - 1 if lap <= 28 else lap - 29
                    compound = "MEDIUM" if lap <= 28 else "SOFT"
                    history.append(info["lap_seconds"] - model.green_pace(lap, compound, age)
                                   - (model.start_penalty if lap == 1 else 0))
            reset, _ = extended.reset(options={"scenario": sc})
            np.testing.assert_array_equal(reset["history"], np.zeros(4))

    def test_initial_scores(self):
        control = DuelingLearner(2101, learning_rate=0.0003)
        agent = HistoryLearner(2101)
        x = np.random.default_rng(5).normal(size=(32, 20)).astype(np.float32)
        np.testing.assert_allclose(agent.values(x), control.values(x[:, :16]), atol=1e-6)
        for a, b in zip(agent.online.parameters(), agent.target.parameters(), strict=True):
            np.testing.assert_array_equal(a.detach().numpy(), b.detach().numpy())


class Replay(unittest.TestCase):
    def test_outcomes(self):
        data = read(DATA)
        validate(data)
        with self.assertRaises(ValueError):
            validate(data.iloc[1:])
        model = RaceModel.load()
        paths = {s: trajectory(s) for s in data.actions.unique()}
        laps = np.arange(62)
        largest = 0
        for (family, seed), group in data.groupby(["family", "case"]):
            case = scenario_case(model, "test", family, seed % 1000000)
            self.assertEqual(case.seed, seed)
            costs = deterministic_costs(model, case.scenario)
            for actions, elapsed in zip(group.actions, group.seconds, strict=True):
                c, ages, pits = paths[actions]
                total = (costs.base[laps, c] + costs.wear[laps, c] * ages).sum()
                largest = max(largest, abs(total + costs.pit[pits].sum() - elapsed))
        print(len(data), "history records checked, max error", largest)
        self.assertLess(largest, 1e-8)


if __name__ == "__main__":
    unittest.main()
