"""Dueling head, inference and evaluation checks."""
import unittest

import numpy as np
import torch

from dueling import DuelingLearner, DuelingPolicy, PaceLearner, checkpoint
from dueling_eval import DATA, RUNS, RaceModel, read, scenario_case, validate
from strategies import deterministic_costs
from test_final import trajectory


class Heads(unittest.TestCase):
    def test_equal_initial_scores(self):
        x = np.random.default_rng(10).normal(size=(30, 16)).astype("float32")
        standard, dueling = PaceLearner(1101), DuelingLearner(1101)
        np.testing.assert_allclose(standard.values(x), dueling.values(x), atol=1e-6)
        np.testing.assert_allclose(dueling.online(torch.from_numpy(x)).detach().numpy(),
                                   dueling.values(x), atol=1e-6)

    def test_scalar_and_advantage(self):
        agent = DuelingLearner(1101)
        x = torch.zeros(1, 16)
        with torch.no_grad():
            before = agent.online(x)
            agent.online[-2].bias[4] += 2
            agent.online[-2].bias[1] += 1
            change = agent.online(x) - before
        torch.testing.assert_close(change, torch.tensor([[2., 3., 2., 2.]]))
        np.testing.assert_allclose(agent.values(x.numpy()), before.numpy() + change.numpy(),
                                   atol=1e-6)

    def test_both_heads_train(self):
        agent = DuelingLearner(1101)
        agent.replay[:128] = 0
        agent.replay[:128, 17] = 1
        agent.steps = 128
        initial = agent.weights[-1].copy()
        agent.update()
        self.assertTrue(np.all(agent.weights[-1][[0, 4]] != initial[[0, 4]]))
        np.testing.assert_array_equal(agent.weights[-1][1:4], initial[1:4])


class Records(unittest.TestCase):
    def test_trained_scores(self):
        x = np.random.default_rng(0).normal(size=(64, 16)).astype("float32")
        for seed in RUNS:
            policy = DuelingPolicy.load(checkpoint(seed))
            model = DuelingLearner(seed)
            for target, source in zip(model.weights, policy.weights, strict=True):
                np.copyto(target, source)
            np.testing.assert_allclose(model.online(torch.from_numpy(x)).detach().numpy(),
                                       policy.values(x), atol=1e-5)

    def test_replay_times(self):
        data = read(DATA)
        validate(data)
        with self.assertRaises(ValueError):
            validate(data.iloc[1:])
        paths = {s: trajectory(s) for s in data.actions.unique()}
        model = RaceModel.load()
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
        print(len(data), "race times checked, max error", largest)
        self.assertLess(largest, 1e-8)


if __name__ == "__main__":
    unittest.main()
