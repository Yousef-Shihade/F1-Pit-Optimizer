"""Check pairing and the two resampling dimensions independently."""
import unittest

import numpy as np
import pandas as pd

from replication_results import DATA, SEEDS, bootstrap, matrices


class ReplicationTests(unittest.TestCase):
    def test_shared_runs(self):
        runs = np.arange(len(SEEDS), dtype=float)[None, :]
        values = bootstrap({"a": runs, "b": -runs}, draws=201)
        self.assertGreater(values["a"].std(), 0)
        np.testing.assert_allclose(values["a"], -values["b"])

    def test_case_variation(self):
        matrix = np.repeat([[0.], [2.]], len(SEEDS), axis=1)
        values = bootstrap({"vary": matrix, "constant": matrix * 0 + 3}, draws=500)
        np.testing.assert_allclose(values["constant"], 3)
        self.assertGreater(values["vary"].std(), 0.5)

    def test_case_integrity(self):
        data = pd.read_csv(DATA)
        matrices(data)
        with self.assertRaises(ValueError):
            matrices(data.iloc[1:])
        with self.assertRaises(ValueError):
            matrices(data.replace({"seed": {701: 999}}))


if __name__ == "__main__":
    unittest.main()
