"""Continuation, selection and race reconstruction checks."""
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json

import numpy as np
import pandas as pd

from budget_train import MODELS, SEEDS, restore, save_state
from budget_eval import (LOCK, SPLITS, config, read, records, select, validate,
                         RaceModel, scenario_case)
from test_final import trajectory
from strategies import deterministic_costs


class Protocol(unittest.TestCase):
    def test_continuation(self):
        with tempfile.TemporaryDirectory() as temp:
            for cls in MODELS.values():
                a, b = cls(33), cls(44)
                rng, other = np.random.default_rng(10), np.random.default_rng(11)
                a.replay.fill(0)
                a.replay[:2048, 17] = rng.normal(size=2048)
                a.steps = 2048
                a.update()
                file = Path(temp) / "test.pt"
                save_state(a, rng, file)
                restore(b, other, file)
                self.assertEqual(rng.random(), other.random())
                a.update()
                b.update()
                for left, right in zip(a.weights, b.weights, strict=True):
                    np.testing.assert_array_equal(left, right)

    def decision(self, gains):
        values = {("fixed", 0, 0): [100.]}
        for model in MODELS:
            for seed, gain in zip(SEEDS, gains, strict=True):
                for budget in (6000, 12000, 24000):
                    values[model, budget, seed] = [100. - (gain if budget == 24000 else 0.)]
        with redirect_stdout(StringIO()):
            table = pd.DataFrame(values).sort_index(axis=1)
            table.columns.names = ["agent", "budget", "seed"]
            return select(table, False)

    def test_gate(self):
        self.assertFalse(self.decision([20, 0, 0, 0, 0, 0])["extend"])
        self.assertFalse(self.decision([.1] * 6)["extend"])
        self.assertTrue(self.decision([1, 1, 1, 1, 0, 0])["extend"])
        self.assertEqual(self.decision([0] * 6)["selected"]["dueling"], 6000)


class Results(unittest.TestCase):
    def test_decisions_and_times(self):
        lock = json.loads(LOCK.read_text())
        model = RaceModel.load()
        laps = np.arange(62)
        for split in SPLITS:
            data = read(records(split))
            budgets = config(split, lock["extended"])
            table = validate(data, split, budgets)
            with self.assertRaises(ValueError):
                validate(data.iloc[1:], split, budgets)
            if split == "validation":
                with redirect_stdout(StringIO()):
                    decision = select(table, lock["extended"])
                self.assertEqual(decision["selected"], lock["selected"])
                self.assertEqual(decision["extend"], lock["extended"])
            paths = {s: trajectory(s) for s in data.actions.unique()}
            largest = 0
            for (family, seed), group in data.groupby(["family", "case"]):
                case = scenario_case(model, split, family, seed % 1000000)
                self.assertEqual(case.seed, seed)
                costs = deterministic_costs(model, case.scenario)
                for actions, elapsed in zip(group.actions, group.seconds, strict=True):
                    c, ages, pits = paths[actions]
                    total = (costs.base[laps, c] + costs.wear[laps, c] * ages).sum()
                    largest = max(largest, abs(total + costs.pit[pits].sum() - elapsed))
            print(split, len(data), largest)
            self.assertLess(largest, 1e-8)


if __name__ == "__main__":
    unittest.main()
