"""Checks for the PPO learner: masking, advantages, update and inference."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from ppo import PPOLearner, PPOPolicy, advantages, NEG
from study import RaceEnv, RaceModel, FAMILIES, scenario_case


class Advantages(unittest.TestCase):
    def test_gae_matches_hand_calculation(self):
        rewards, values = [1.0, 2.0, 3.0], [0.5, 1.0, 1.5]
        adv, ret = advantages(rewards, values, gamma=1.0, lam=1.0)
        # lambda = 1: advantage is the full return minus the value baseline.
        np.testing.assert_allclose(adv, [6 - 0.5, 5 - 1.0, 3 - 1.5])
        np.testing.assert_allclose(ret, [6, 5, 3])

    def test_final_step_does_not_bootstrap(self):
        adv, _ = advantages([4.0], [1.0])
        self.assertAlmostEqual(float(adv[0]), 3.0)


class Learner(unittest.TestCase):
    def setUp(self):
        self.model = RaceModel.load()
        self.env = RaceEnv(self.model, include_pace=True)
        self.agent = PPOLearner(7)
        self.scenario = scenario_case(self.model, "train", FAMILIES[2], 1).scenario

    def test_illegal_actions_have_zero_probability(self):
        x = torch.randn(5, 16)
        mask = torch.tensor([[1, 0, 0, 0], [1, 1, 0, 0], [1, 0, 1, 1],
                             [0, 1, 1, 1], [1, 1, 1, 1]], dtype=torch.bool)
        probs = self.agent.distribution(x, mask).exp()
        self.assertTrue((probs[~mask] < 1e-12).all())
        np.testing.assert_allclose(probs.sum(1).detach().numpy(), 1, atol=1e-6)
        self.assertLess(NEG, -1e8)

    def test_race_is_legal_and_complete(self):
        rows, seconds = self.agent.play(self.env, self.scenario)
        self.assertEqual(len(rows["reward"]), 62)
        self.assertGreater(seconds, 5000)
        self.assertTrue(all(m[a] for m, a in zip(rows["mask"], rows["action"])))

    def test_update_changes_weights_and_stays_finite(self):
        races = [self.agent.play(self.env, self.scenario)[0] for _ in range(4)]
        before = [w.copy() for w in self.agent.weights]
        stats = self.agent.learn(races)
        self.assertTrue(np.isfinite(stats["loss"]))
        self.assertTrue(any(not np.array_equal(a, b)
                            for a, b in zip(before, self.agent.weights)))

    def test_numpy_policy_matches_torch_actor(self):
        x = np.random.default_rng(0).normal(size=(32, 16)).astype("float32")
        expected = self.agent.actor(torch.from_numpy(x)).detach().numpy()
        np.testing.assert_allclose(self.agent.logits(x), expected, atol=1e-5)

    def test_save_load_and_legal_choice(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ppo.npz"
            self.agent.save(path)
            policy = PPOPolicy.load(path)
        obs, info = self.env.reset(options={"scenario": self.scenario})
        action = policy.choose(obs, info["action_mask"])
        self.assertTrue(info["action_mask"][action])
        with self.assertRaises(ValueError):
            PPOPolicy([np.zeros((2, 2))] * 6)


if __name__ == "__main__":
    unittest.main()
