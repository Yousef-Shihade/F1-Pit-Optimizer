"""Check the age ablation and controlled Q probe."""
import unittest

import numpy as np

from study import RaceModel, SEEDS
from timing import ExactAge, cases
from timing_probe import observations, probe
from pace import load_policy


class TimingTests(unittest.TestCase):
    def test_only_age_changes(self):
        base = load_policy("pace", 17, True)
        exact = ExactAge(base.weights)
        it = observations(RaceModel.load())
        for age in range(50):
            _, _, obs, _ = next(it)
            a, b = base.encode(obs), exact.encode(obs)
            np.testing.assert_array_equal(np.delete(a, 1), np.delete(b, 1))
            self.assertAlmostEqual(b[1], age / 62)
            self.assertEqual(obs["tyre_age"], age)

    def test_seed_prefix(self):
        for seed in SEEDS:
            _, eps = next(cases(RaceModel.load(), seed))
            self.assertAlmostEqual(eps, .03 + .22 * (1 - 1 / 4800))

    def test_probe_margin(self):
        model = RaceModel.load()
        base = load_policy("pace", 29, True)
        data = probe(model, {("bins_6000", 29): base})
        for (_, lap, obs, mask), row in zip(observations(model), data.itertuples(), strict=True):
            self.assertEqual(row.lap, lap)
            action = base.choose(obs, mask)
            self.assertEqual(action, 0 if row.margin >= 0 else row.pit)


if __name__ == "__main__":
    unittest.main()
