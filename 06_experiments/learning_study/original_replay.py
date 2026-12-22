"""Exploratory replay of the original three agents on replication cases."""
import pandas as pd

from study import HERE, RaceEnv, RaceModel, policies, rollout, scenario_case
from replication_results import DATA, COUNTS

if __name__ == "__main__":
    data = pd.read_csv(DATA)
    initial = data[(data.seed == 0) & (data.family == "safety_car")].set_index("case")
    model = RaceModel.load()
    env = RaceEnv(model, include_pace=False)
    cases = [scenario_case(model, "test", "safety_car", 50000 + i)
             for i in range(COUNTS["safety_car"])]
    rows = []
    for name, seed, agent, pace in policies(model):
        if name == "q_age":
            for case in cases:
                result = rollout(env, agent, case.scenario)
                rows.append((seed, case.seed, initial.at[case.seed, "seconds"] - result["seconds"]))
    frame = pd.DataFrame(rows, columns=["seed", "case", "saved"])
    if frame.pivot(index="case", columns="seed", values="saved").count().to_dict() != {
        17: 2048, 29: 2048, 43: 2048
    }:
        raise ValueError("Incomplete replay")
    frame.to_csv(HERE / "original_replay.csv.gz", index=False,
                 compression={"method": "gzip", "mtime": 0})
    print(frame.groupby("seed").saved.mean(), frame.saved.mean())
