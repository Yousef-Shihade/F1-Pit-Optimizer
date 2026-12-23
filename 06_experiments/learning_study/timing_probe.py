"""Probe action preferences on common, forced medium-stint observations."""
import numpy as np
import pandas as pd

from study import HERE, SEEDS, RaceEnv, RaceModel, scenario_case
from pace import load_policy

START = 90000
COUNT = 128


def observations(model):
    env = RaceEnv(model, include_pace=True)
    for i in range(START, START + COUNT):
        case = scenario_case(model, "validation", "predictable_wear", i)
        obs, info = env.reset(options={"scenario": case.scenario})
        for lap in range(1, 51):
            yield case.seed, lap, obs, info["action_mask"]
            obs, _, _, _, info = env.step(0)


def probe(model, agents):
    rows = []
    for case, lap, obs, mask in observations(model):
        for (name, seed), policy in agents.items():
            q = policy.values(policy.encode(obs))
            pit = 1 + int(np.argmax(np.where(mask[1:], q[1:], -np.inf)))
            rows.append((name, seed, case, lap, pit, 30 * float(q[0] - q[pit])))
    return pd.DataFrame(rows, columns=["variant", "seed", "case", "lap", "pit", "margin"])


if __name__ == "__main__":
    agents = {("bins_6000", s): load_policy("pace", s, True) for s in SEEDS}
    data = probe(RaceModel.load(), agents)
    print(data[data.lap.isin([26, 28, 32, 36, 40, 44])].groupby(
        ["seed", "lap"]).margin.agg(["mean", lambda x: (x > 0).mean()]))
