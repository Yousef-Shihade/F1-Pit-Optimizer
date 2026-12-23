"""Train matched budget trajectories and preserve full continuation state."""
import argparse
import json

import numpy as np

from study import OUT, FAMILIES, RaceModel, RaceEnv, scenario_case
from dueling import DuelingLearner, PaceLearner, FROZEN

SEEDS = tuple(range(2101, 2107))
MODELS = {"standard": PaceLearner, "dueling": DuelingLearner}
BASE = (6000, 12000, 24000)


def path(kind, seed, budget):
    return FROZEN / f"budget_{kind}_{seed}_{budget}.npz"


def save_state(agent, rng, file):
    import torch
    torch.save(dict(online=agent.online.state_dict(), target=agent.target.state_dict(),
                    optimizer=agent.optimizer.state_dict(), replay=torch.from_numpy(agent.replay),
                    steps=agent.steps, updates=agent.updates,
                    random=json.dumps(rng.bit_generator.state),
                    buffer_random=json.dumps(agent.rng.bit_generator.state)), file)


def restore(agent, rng, file):
    import torch
    state = torch.load(file, map_location="cpu", weights_only=True)
    agent.online.load_state_dict(state["online"])
    agent.target.load_state_dict(state["target"])
    agent.optimizer.load_state_dict(state["optimizer"])
    agent.replay[:] = state["replay"].numpy()
    agent.steps, agent.updates = state["steps"], state["updates"]
    rng.bit_generator.state = json.loads(state["random"])
    agent.rng.bit_generator.state = json.loads(state["buffer_random"])


def train(kind, seed, extend):
    model = RaceModel.load()
    env = RaceEnv(model, include_pace=True)
    agent = MODELS[kind](seed, learning_rate=0.0003)
    rng = np.random.default_rng(seed)
    state = OUT / f"resume_{kind}_{seed}.pt"
    if extend:
        restore(agent, rng, state)
        if agent.steps != 24000 * 62:
            raise ValueError("Invalid continuation")
    start = 500000 + 16000 * SEEDS.index(seed)
    for i in range(agent.steps // 62, 48000 if extend else 24000):
        case = scenario_case(model, "train", FAMILIES[i % 3], start + i // 3)
        eps = 0.03 + 0.22 * max(0, 1 - (i + 1) / 4800)
        agent.episode(env, case.scenario, rng, eps)
        if (i + 1) % 6000 == 0:
            print(kind, seed, i + 1, flush=True)
        if i + 1 in (*BASE, 48000):
            agent.save(path(kind, seed, i + 1))
    if not extend:
        save_state(agent, rng, state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=MODELS)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("--extend", action="store_true")
    args = parser.parse_args()
    train(args.kind, args.seed, args.extend)
