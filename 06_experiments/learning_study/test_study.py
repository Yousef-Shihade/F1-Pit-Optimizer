"""Regression checks for neural inference and experimental pairing."""
import unittest

import numpy as np
import pandas as pd
import torch

from study import HERE, SEEDS, ShapingOnly, Encoder
from network import Learner, targets
from compare import validate


class TestStudy(unittest.TestCase):
    def test_double_targets(self):
        online = torch.tensor([[9., 2., 3.], [1., 2., 3.]])
        target = torch.tensor([[0., 7., 4.], [1., 2., 3.]])
        legal = torch.tensor([[False, True, True], [False, False, False]])
        result = targets(online, target, legal, torch.tensor([-1., -2.]))
        torch.testing.assert_close(result, torch.tensor([3., -2.]))

    def test_shared_parameters(self):
        agent = Learner(17)
        x = np.ones(14, dtype=np.float32)
        with torch.no_grad():
            agent.online[-1].bias.add_(1)
            expected = agent.online(torch.from_numpy(x)).numpy()
        np.testing.assert_allclose(agent.values(x), expected, atol=1e-6)

    def test_zero_prior(self):
        agent = ShapingOnly(Encoder(False), object(), 0.05)
        self.assertEqual(agent.row((0,) * 9), (0.,) * 4)

    def test_cohort(self):
        data = pd.read_csv(HERE / "races.csv.gz")
        self.assertEqual(len(data), 6144)
        self.assertTrue((data.case % 1000000).between(10000, 10127).all())
        for name in ("cold", "shaped", "dqn", "q_age"):
            self.assertEqual(set(data[data.policy == name].seed), set(SEEDS))
        with self.assertRaises(ValueError):
            validate(data.iloc[1:])

    def test_mislabeled_pairing(self):
        data = pd.read_csv(HERE / "races.csv.gz")
        validate(data)
        for column, value in [("seed", 999), ("case", 300000001),
                              ("stops", 6), ("first_stop", 62)]:
            bad = data.copy()
            bad.loc[bad[column] == bad[column].iloc[0], column] = value
            with self.subTest(column=column), self.assertRaises(ValueError):
                validate(bad)

    def test_nonfinite_network(self):
        from network import Policy

        policy = Policy.load(HERE / "frozen" / "dqn_17_6000.npz")
        policy.weights[0][0, 0] = np.nan
        with self.assertRaises(ValueError):
            Policy(policy.weights)

    def test_target_sync(self):
        agent = Learner(17, target_interval=2)
        agent.replay[:128] = 0
        agent.replay[:128, 15] = 1
        agent.steps = 128
        agent.update()
        self.assertFalse(torch.equal(agent.online[-1].bias, agent.target[-1].bias))
        agent.update()
        for online, target in zip(agent.online.parameters(), agent.target.parameters()):
            torch.testing.assert_close(online, target)


if __name__ == "__main__":
    unittest.main()
