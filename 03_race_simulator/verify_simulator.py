"""Verify race accounting and illustrate two strategies on one scenario."""

import json
from pathlib import Path

from gymnasium.utils.env_checker import check_env
import matplotlib
import numpy as np

from race_env import RaceEnv, STAY_OUT, make_scenario
from race_model import COMPOUNDS, RaceModel

matplotlib.use("Agg")
import matplotlib.pyplot as plt


STAGE = Path(__file__).resolve().parent


def run_schedule(env: RaceEnv, scenario, pit_lap: int) -> np.ndarray:
    """Run a one-stop medium-to-hard schedule and return elapsed lap times."""
    observation, info = env.reset(
        options={"scenario": scenario, "starting_compound": "MEDIUM"}
    )
    times = []
    for lap in range(1, env.model.race_laps + 1):
        action = 1 + COMPOUNDS.index("HARD") if lap == pit_lap else STAY_OUT
        assert info["action_mask"][action] == 1
        observation, reward, terminated, truncated, info = env.step(action)
        times.append(-reward)
        assert env.observation_space.contains(observation)
        assert not truncated
        assert terminated == (lap == env.model.race_laps)
    assert np.isclose(sum(times), info["elapsed_seconds"])
    assert observation["compounds_used"].sum() == 2
    return np.array(times)


def verify_accounting(model: RaceModel) -> None:
    check_env(RaceEnv(model, include_pace=True), skip_render_check=True)
    env = RaceEnv(model, include_pace=True)
    scenario = make_scenario(model, np.random.default_rng(1), stochastic=False)
    observation, _ = env.reset(options={"scenario": scenario})
    assert observation["tyre_age"] == 0 and observation["pace_available"] == 0
    observation, reward, _, _, info = env.step(STAY_OUT)
    assert observation["tyre_age"] == 1 and observation["pace_available"] == 1
    assert np.isclose(-reward, info["elapsed_seconds"])
    hards = 1 + COMPOUNDS.index("HARD")
    observation, reward, _, _, info = env.step(hards)
    assert observation["tyre_age"] == 0 and observation["pace_available"] == 0
    assert observation["inventory"][hards - 1] == 1
    assert np.isclose(info["pit_loss_seconds"], model.pit_losses["GREEN"])
    assert np.isclose(-reward, info["lap_seconds"] + info["pit_loss_seconds"])

    env.reset(options={"scenario": scenario})
    for _ in range(model.race_laps - 2):
        env.step(STAY_OUT)
    mask = env.action_mask()
    assert mask[STAY_OUT] == 0 and mask[2] == 0 and mask[hards] == 1
    try:
        env.step(STAY_OUT)
    except ValueError:
        pass
    else:
        raise AssertionError("The simulator allowed an illegal dry finish.")
    observation, _, _, _, _ = env.step(hards)
    assert observation["laps_remaining"] == 1
    assert env.action_mask().tolist() == [1, 0, 0, 0]
    _, _, terminated, _, info = env.step(STAY_OUT)
    assert terminated and not info["action_mask"].any()

    first = make_scenario(model, np.random.default_rng(21))
    second = make_scenario(model, np.random.default_rng(21))
    assert np.array_equal(
        run_schedule(env, first, 25), run_schedule(env, second, 25),
    )
    for seed in range(16):
        rng = np.random.default_rng(seed)
        observation, info = env.reset(seed=seed)
        total = 0.0
        for lap in range(1, model.race_laps + 1):
            legal = np.flatnonzero(info["action_mask"])
            assert len(legal) > 0
            action = int(rng.choice(legal))
            observation, reward, terminated, truncated, info = env.step(action)
            assert env.observation_space.contains(observation)
            assert not truncated and terminated == (lap == model.race_laps)
            total -= reward
        assert observation["compounds_used"].sum() >= 2
        assert np.isclose(total, info["elapsed_seconds"])


def main() -> None:
    model = RaceModel.load()
    verify_accounting(model)
    windows = ((20, 22, "SC"), (43, 44, "VSC"))
    scenario = make_scenario(
        model, np.random.default_rng(7), windows, stochastic=False,
    )
    env = RaceEnv(model)
    early = run_schedule(env, scenario, 21)
    late = run_schedule(env, scenario, 30)
    laps = np.arange(1, model.race_laps + 1)
    report = {
        "gymnasium_checks": "passed",
        "masked_random_races": 16,
        "race_laps": model.race_laps,
        "scenario": "Deterministic synthetic SC/VSC lap windows",
        "phase_windows": windows,
        "pit_on_sc_lap_21_seconds": float(early.sum()),
        "pit_on_green_lap_30_seconds": float(late.sum()),
        "early_stop_time_saved_seconds": float(late.sum() - early.sum()),
    }
    (STAGE / "artifacts" / "simulator_check.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8",
    )
    fig, axes = plt.subplots(
        2, 1, figsize=(11, 6.8), sharex=True, layout="constrained",
    )
    for ax in axes:
        for start, end, phase in windows:
            ax.axvspan(
                start - 0.5, end + 0.5,
                color="#ead39e" if phase == "SC" else "#d7e6f2",
                alpha=0.7, label=phase if ax is axes[0] else None,
            )
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    axes[0].plot(laps, early, color="#b83936", label="Pit lap 21")
    axes[0].plot(laps, late, color="#315b86", label="Pit lap 30")
    axes[0].set_ylabel("Elapsed seconds per lap")
    axes[0].legend(frameon=False, ncols=4)
    axes[1].plot(laps, np.cumsum(late - early), color="#315b86", linewidth=2)
    axes[1].axhline(0, color="#333333", linestyle="--", linewidth=1)
    axes[1].set(xlabel="Race lap", ylabel="Lap-21 stop time saved (s)")
    fig.suptitle("Illustrative strategy comparison | simulated conditions",
                 fontsize=16, fontweight="bold")
    fig.savefig(STAGE / "figures" / "simulator_example.png", dpi=165,
                facecolor="white")
    plt.close(fig)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
