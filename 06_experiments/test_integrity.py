"""Regression checks for race timing, masked TD updates and paired analysis."""
import unittest
from dataclasses import replace
from itertools import product

import numpy as np
import pandas as pd

from evaluate import QAgent, RaceEnv, RaceModel, scenario_cohort
from analyze import LABELS, validate_pairs
from q_learning import Encoder
from race_env import make_scenario


class IntegrityTests(unittest.TestCase):
    def test_mask_matches_independent_short_race_rules(self):
        model = replace(RaceModel.load(), race_laps=6)
        env = RaceEnv(model)
        for actions in product(range(4), repeat=5):
            # A stop consumes a new set. The starting medium is already used.
            allowed = (
                actions.count(1) <= 2 and actions.count(2) <= 1
                and actions.count(3) <= 2 and bool({1, 3}.intersection(actions))
            )
            _, info = env.reset(options={"stochastic": False})
            for action in (*actions, 0):
                if not info["action_mask"][action]:
                    self.assertFalse(allowed, actions)
                    break
                _, _, done, _, info = env.step(action)
            else:
                self.assertTrue(allowed and done, actions)

    def test_future_phase_hidden(self):
        model = RaceModel.load()
        env = RaceEnv(model, include_pace=True)
        traces = []
        for windows in [(), ((5, 6, "SC"),)]:
            scenario = make_scenario(model, np.random.default_rng(5), windows)
            obs, _ = env.reset(options={"scenario": scenario})
            trace = []
            for _ in range(4):
                trace.append(Encoder(True).key(obs))
                obs, reward, _, _, _ = env.step(0)
                trace.append(reward)
            traces.append((trace, obs["track_phase"]))
        self.assertEqual(traces[0][0], traces[1][0])
        self.assertNotEqual(traces[0][1], traces[1][1])

    def test_masked_target_and_terminal(self):
        agent = QAgent(Encoder(False), learning_rate=1.0)
        agent.values[(2,)] = [999, 3, 999, 1]
        agent.update((1,), 0, -2, (2,), (1, 3))
        self.assertEqual(agent.values[(1,)][0], 1)
        agent.update((3,), 1, -7, None, ())
        self.assertEqual(agent.values[(3,)][1], -7)

    def test_disjoint_splits(self):
        sets = []
        for split in ("train", "validation", "test"):
            cases = scenario_cohort(RaceModel.load(), split, 128)
            sets.append({case.seed for case in cases})
        self.assertEqual(len(set.union(*sets)), 3 * 384)

    def test_incomplete_pair_rejected(self):
        # Exercise the protocol without depending on local evaluation outputs.
        cases = scenario_cohort(RaceModel.load(), "test", 128)
        rows = []
        for case in cases:
            conditions = ["nominal"]
            if case.family == "safety_car":
                conditions.extend(["SC -8 s", "SC +8 s", "Soft +50%"])
            for condition, strategy in product(conditions, ("fixed", *LABELS)):
                seeds = (17, 29, 43) if strategy.startswith("q_") else (0,)
                rows.extend((condition, case.family, case.seed, strategy, seed)
                            for seed in seeds)
        frame = pd.DataFrame(rows, columns=["condition", "family", "scenario",
                                           "strategy", "seed"])
        frame["actions"] = "0" * 27 + "1" + "0" * 34
        frame["seconds"] = 6200.0
        self.assertEqual(len(frame), 9216)
        validate_pairs(frame)
        with self.assertRaises(ValueError):
            validate_pairs(frame.iloc[1:])
        with self.assertRaises(ValueError):
            validate_pairs(pd.concat([frame, frame.iloc[:1]]))


if __name__ == "__main__":
    unittest.main()
