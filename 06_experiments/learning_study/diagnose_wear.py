"""Post-hoc paired diagnosis of predictable-wear decisions."""
import matplotlib
import numpy as np
import pandas as pd

from study import HERE, SEEDS, RaceEnv, RaceModel, policies, rollout, scenario_case
from pace import load_policy
from race_model import COMPOUNDS
from strategies import deterministic_costs

matplotlib.use("Agg")
import matplotlib.pyplot as plt


class ZeroResidual:
    """Suppress only the measured deviation, preserving the history flag."""

    def __init__(self, agent):
        self.agent = agent

    def choose(self, obs, mask):
        clean = dict(obs, recent_pace_residual=np.zeros(1, dtype=np.float32))
        return self.agent.choose(clean, mask)


def nominal(model, lap, compound):
    return sum(model.green_pace(t, "MEDIUM" if t <= lap else compound,
                                t - 1 if t <= lap else t - lap - 1)
               for t in range(1, 63))


def stop(result):
    indices = np.flatnonzero(result["actions"])
    if len(indices) != 1:
        raise ValueError("Decomposition requires one stop")
    i = indices[0]
    return i + 1, COMPOUNDS[result["actions"][i] - 1]


def diagnose():
    model = RaceModel.load()
    agents = {(name, seed): policy for name, seed, policy, _ in policies(model)
              if name in ("fixed", "rolling_pace")}
    agents.update({("pace", seed): load_policy("pace", seed, True) for seed in SEEDS})
    saved = pd.read_csv(HERE / "pace_races.csv.gz").set_index(["case", "agent", "seed"])
    env = RaceEnv(model, include_pace=True)
    rows = []
    for i in range(256):
        case = scenario_case(model, "test", "predictable_wear", 80000 + i)
        sc = case.scenario
        pits = deterministic_costs(model, sc).pit
        fixed = rollout(env, agents["fixed", 0], sc)
        assert stop(fixed) == (28, "SOFT")
        for (name, seed), agent in agents.items():
            run = rollout(env, agent, sc)
            np.testing.assert_allclose(run["seconds"], saved.at[(case.seed, name, seed), "seconds"],
                                       atol=1e-8, rtol=0)
            lap, tire = stop(run)
            clean = rollout(env, ZeroResidual(agent), sc)
            clean_lap, clean_tire = stop(clean)
            timing = nominal(model, lap, "SOFT") - nominal(model, 28, "SOFT")
            compound = nominal(model, lap, tire) - nominal(model, lap, "SOFT")
            pit = pits[lap - 1] - pits[27]
            loss = run["seconds"] - fixed["seconds"]
            np.testing.assert_allclose(loss, timing + compound + pit, atol=1e-8, rtol=0)
            rows.append((case.seed, name, seed, lap, tire, timing, compound, pit, loss,
                         clean_lap, clean_tire, clean["seconds"] - fixed["seconds"]))
    data = pd.DataFrame(rows, columns=["case", "agent", "seed", "lap", "tire", "timing",
                                       "compound", "pit", "loss", "zero_lap", "zero_tire",
                                       "zero_loss"])
    data.to_csv(HERE / "wear_diagnosis.csv", index=False, float_format="%.8f")
    print(data.groupby(["agent", "seed", "tire", "zero_tire"]).mean().round(3).to_string())
    print(data[data.agent == "pace"].mean(numeric_only=True))
    print(data.groupby(["agent", "seed"]).lap.agg(["min", "median", "max"]))
    print("Best nominal soft lap", min(range(1, 62), key=lambda t: nominal(model, t, "SOFT")))
    return data


def plot(data):
    model = RaceModel.load()
    pace = data[data.agent == "pace"]
    curvature = (model.wear_rates["MEDIUM"] + model.wear_rates["SOFT"]) / 2
    spread = curvature * pace.groupby("seed").lap.var(ddof=0).mean()
    print("Timing cost from within-seed variance", spread)
    print("Mean timing offset cost", pace.timing.mean() - spread)
    print("Fraction later than fixed", (pace.lap > 28).mean())
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    fig.subplots_adjust(top=.77, bottom=.19, left=.09, right=.97, wspace=.33)
    fig.text(.05, .91, "Predictable wear: the cost of waiting to pit",
             weight="bold", size=17, color="#173750")
    fig.text(.05, .83, "Every strategy switched from medium to soft once. "
             "The fixed strategy pitted on lap 28.")
    left, right = axes
    laps = np.arange(18, 55)
    costs = [nominal(model, t, "SOFT") - nominal(model, 28, "SOFT") for t in laps]
    left.plot(laps, costs, color="#276385", lw=2.5)
    left.axvline(28, color="#334352", ls="--")
    left.axhline(0, color="#334352", lw=.8)
    left.set(xlabel="Pit lap", ylabel="Extra seconds from timing alone")
    groups = [data[data.agent == "rolling_pace"], *[pace[pace.seed == s] for s in SEEDS]]
    for i, group in enumerate(groups):
        xs, counts = np.unique(group.lap, return_counts=True)
        right.scatter(xs, np.full(len(xs), i), s=counts * 3, color="#00786d", alpha=.8)
        right.scatter(group.zero_lap.iloc[0], i, marker="x", color="#bd4525", s=85, lw=2)
    right.axvline(28, color="#334352", ls="--")
    right.set_yticks(range(4), ["Planner", "DQN 17", "DQN 29", "DQN 43"])
    right.set(xlabel="Pit lap", ylim=(3.6, -.6), xlim=(18, 55))
    fig.text(.05, .04, "Larger dots indicate more races. Orange crosses show the stop "
             "when reported pace deviation is set to zero.")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.2)
        ax.set_axisbelow(True)
    fig.savefig(HERE / "wear_diagnosis.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    import sys
    plot(pd.read_csv(HERE / "wear_diagnosis.csv") if "--plot-only" in sys.argv else diagnose())
