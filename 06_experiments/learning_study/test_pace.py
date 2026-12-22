"""Regression tests for observation timing, rewards and replay."""
import unittest

import numpy as np

from study import RaceEnv, RaceModel, scenario_case
from pace import PaceLearner


class TestPace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = RaceModel.load()
        cls.agent = PaceLearner(17, learning_rate=0.0003)

    def test_history_and_reset(self):
        scenario = scenario_case(self.model, "train", "fast_wear", 90200).scenario
        env = RaceEnv(self.model, include_pace=True)
        obs, _ = env.reset(options={"scenario": scenario})
        np.testing.assert_array_equal(self.agent.encode(obs)[-2:], [0, 0])
        obs, *_ = env.step(0)
        encoded = self.agent.encode(obs)
        self.assertEqual(encoded[-1], 1)
        self.assertAlmostEqual(encoded[-2], obs["recent_pace_residual"][0] / 2)
        obs, *_ = env.step(1)
        np.testing.assert_array_equal(self.agent.encode(obs)[-2:], [0, 0])

    def test_control_inputs(self):
        scenario = scenario_case(self.model, "train", "fast_wear", 90201).scenario
        vectors = []
        for flag in (False, True):
            env = RaceEnv(self.model, include_pace=flag)
            env.reset(options={"scenario": scenario})
            obs, *_ = env.step(0)
            vectors.append(self.agent.encode(obs))
        np.testing.assert_array_equal(vectors[0][:14], vectors[1][:14])
        np.testing.assert_array_equal(vectors[0][-2:], [0, 0])

    def test_reference_invariance(self):
        scenario = scenario_case(self.model, "train", "safety_car", 90202).scenario
        totals = []
        for stop in (18, 36):
            env = RaceEnv(self.model, include_pace=True)
            obs, _ = env.reset(options={"scenario": scenario})
            adjusted = 0
            for lap in range(1, 63):
                base = self.agent.reference(self.model, lap, obs)
                obs, reward, _, _, info = env.step(int(lap == stop))
                adjusted += (reward + base) / 30
            totals.append((info["elapsed_seconds"], adjusted))
        self.assertAlmostEqual(totals[0][0] - totals[1][0],
                               30 * (totals[1][1] - totals[0][1]))


if __name__ == "__main__":
    unittest.main()
