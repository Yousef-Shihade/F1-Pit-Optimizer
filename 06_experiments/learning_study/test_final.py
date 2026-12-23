"""Check paired resampling, experiment separation and all recorded race costs."""
import unittest

import numpy as np

from final_eval import START, N, RUNS, RaceModel, read, validate, scenario_case
from final_analysis import resample
from strategies import deterministic_costs


def trajectory(actions):
    """Rebuild tire sequences from pit codes independently of RaceEnv."""
    stops = np.array([int(a) for a in actions])
    if stops[-1] or not np.isin(stops, [1, 3]).any():
        raise ValueError("Illegal dry-race finish")
    if np.any(np.bincount(stops, minlength=4)[1:] > [2, 1, 2]):
        raise ValueError("Tire inventory exceeded")
    laps = np.arange(62)
    starts = np.r_[0, np.flatnonzero(stops) + 1]
    stints = np.searchsorted(starts, laps, side="right") - 1
    compounds = np.r_[1, stops[stops > 0] - 1][stints]
    return compounds, laps - starts[stints], stops > 0


class FinalStudy(unittest.TestCase):
    def test_resampling(self):
        x = np.arange(12, dtype=float).reshape(4, 3)
        matrix = np.stack([x, -x, np.ones_like(x)], axis=2)
        draws = resample([matrix], draws=503)[0]
        np.testing.assert_allclose(draws[:, 0], -draws[:, 1])
        np.testing.assert_allclose(draws[:, 2], 1)
        self.assertGreater(draws[:, 0].std(), 1)

    def test_shared_training_indices(self):
        signal = np.arange(12, dtype=float).reshape(1, 12, 1)
        a, b = resample([signal, -signal], draws=201)
        np.testing.assert_allclose(a, -b)
        self.assertGreater(a.std(), 0)

    def test_schedule(self):
        c, ages, pits = trajectory("0" * 27 + "1" + "0" * 34)
        self.assertEqual((c[27], ages[27], c[28], ages[28]), (1, 27, 0, 0))
        self.assertEqual(pits.sum(), 1)
        for schedule in ["0" * 62, "111" + "0" * 59, "0" * 61 + "1"]:
            with self.assertRaises(ValueError):
                trajectory(schedule)

    def test_training_ranges(self):
        indices = {400000 + 2000 * j + t for j in range(len(RUNS)) for t in range(2000)}
        self.assertEqual(len(indices), 24000)
        self.assertTrue(indices.isdisjoint(range(START, START + N)))

    def test_pairing(self):
        data = read()
        validate(data)
        with self.assertRaises(ValueError):
            validate(data.iloc[1:])
        with self.assertRaises(ValueError):
            validate(data.replace({"seed": {1101: 17}}))

    def test_all_times(self):
        model = RaceModel.load()
        data = read()
        paths = {s: trajectory(s) for s in data.actions.unique()}
        laps = np.arange(62)
        largest = 0
        for (family, case), group in data.groupby(["family", "case"]):
            scenario = scenario_case(model, "test", family, case % 1000000)
            self.assertEqual(scenario.seed, case)
            costs = deterministic_costs(model, scenario.scenario)
            for actions, elapsed in zip(group.actions, group.seconds, strict=True):
                c, ages, pits = paths[actions]
                total = (costs.base[laps, c] + costs.wear[laps, c] * ages).sum()
                largest = max(largest, abs(total + costs.pit[pits].sum() - elapsed))
        print(len(data), "times checked, max error", largest)
        self.assertLess(largest, 1e-8)


if __name__ == "__main__":
    unittest.main()
