"""Masked PPO actor-critic for the pit-stop problem, with NumPy inference.

Uses the same 16 features, phase-adjusted reward and training scenarios as the
pace-aware Double DQN, so the two learners are compared on equal footing.
"""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / "06_experiments" / "learning_study"
sys.path.insert(0, str(STUDY))

from pace import PacePolicy  # noqa: E402  (shared features and reward reference)

WIDTH, HIDDEN, ACTIONS = 16, 64, 4
HORIZON = 62
NEG = -1e9


def advantages(rewards, values, gamma=1.0, lam=0.95):
    """GAE for one finished race. The race ends for real, so the final bootstrap is 0."""
    last, out = 0.0, np.zeros(len(rewards), dtype=np.float32)
    nxt = 0.0
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * nxt - values[t]
        last = delta + gamma * lam * last
        out[t] = last
        nxt = values[t]
    return out, out + np.asarray(values, dtype=np.float32)


class PPOPolicy(PacePolicy):
    """Frozen actor: greedy over legal actions, no PyTorch needed."""

    def __init__(self, weights):
        shapes = [(HIDDEN, WIDTH), (HIDDEN,), (HIDDEN, HIDDEN), (HIDDEN,),
                  (ACTIONS, HIDDEN), (ACTIONS,)]
        if [w.shape for w in weights] != shapes or any(
            not np.isfinite(w).all() for w in weights
        ):
            raise ValueError("Invalid PPO actor parameters")
        self.weights = weights

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            return cls([archive[f"arr_{i}"] for i in range(6)])

    def logits(self, x):
        w, b, v, c, u, d = self.weights
        hidden = np.maximum(x @ w.T + b, 0)
        return np.maximum(hidden @ v.T + c, 0) @ u.T + d

    def choose(self, observation, mask):
        scores = self.logits(self.encode(observation))
        return int(np.argmax(np.where(mask, scores, -np.inf)))


class PPOLearner(PPOPolicy):
    def __init__(self, seed, learning_rate=3e-4, clip=0.2, entropy=0.01,
                 epochs=4, batch=256, lam=0.95, gamma=1.0):
        import torch
        from torch import nn

        torch.set_num_threads(1)
        torch.manual_seed(seed)
        self.torch = torch
        self.clip, self.entropy, self.epochs = clip, entropy, epochs
        self.batch, self.lam, self.gamma = batch, lam, gamma
        self.actor = nn.Sequential(
            nn.Linear(WIDTH, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, HIDDEN),
            nn.ReLU(), nn.Linear(HIDDEN, ACTIONS))
        self.critic = nn.Sequential(
            nn.Linear(WIDTH, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, HIDDEN),
            nn.ReLU(), nn.Linear(HIDDEN, 1))
        super().__init__([p.detach().numpy() for p in self.actor.parameters()])
        self.optimizer = torch.optim.Adam(
            [*self.actor.parameters(), *self.critic.parameters()], lr=learning_rate)
        self.rng = np.random.default_rng(seed + 1000)
        self.steps = self.updates = 0

    def distribution(self, x, mask):
        """Log-probabilities over legal actions (illegal ones get probability 0)."""
        scores = self.actor(x).masked_fill(~mask, NEG)
        return self.torch.log_softmax(scores, dim=-1)

    def play(self, env, scenario):
        """Sample one race from the current policy and return its trajectory."""
        obs, info = env.reset(options={"scenario": scenario})
        rows = {k: [] for k in ("x", "mask", "action", "logp", "value", "reward")}
        torch = self.torch
        for lap in range(HORIZON):
            x = self.encode(obs)
            mask = info["action_mask"].astype(bool)
            reference = self.reference(env.model, lap + 1, obs)
            with torch.no_grad():
                xt, mt = torch.from_numpy(x)[None], torch.from_numpy(mask)[None]
                logp = self.distribution(xt, mt)[0]
                action = int(torch.multinomial(logp.exp(), 1))
                value = float(self.critic(xt)[0, 0])
            obs, reward, done, truncated, info = env.step(action)
            if truncated or done != (lap == HORIZON - 1) or done == bool(
                info["action_mask"].any()
            ):
                raise ValueError("Inconsistent termination or action mask")
            for key, item in zip(rows, (x, mask, action, float(logp[action]), value,
                                        (reward + reference) / 30)):
                rows[key].append(item)
            self.steps += 1
        return rows, info["elapsed_seconds"]

    def learn(self, races):
        """One PPO update from a list of finished races."""
        torch = self.torch
        data = {k: [] for k in ("x", "mask", "action", "logp", "adv", "ret")}
        for rows in races:
            adv, ret = advantages(rows["reward"], rows["value"], self.gamma, self.lam)
            for key, items in (("x", rows["x"]), ("mask", rows["mask"]),
                               ("action", rows["action"]), ("logp", rows["logp"])):
                data[key].extend(items)
            data["adv"].extend(adv)
            data["ret"].extend(ret)
        x = torch.from_numpy(np.asarray(data["x"], dtype=np.float32))
        mask = torch.from_numpy(np.asarray(data["mask"], dtype=bool))
        action = torch.tensor(data["action"])
        old = torch.tensor(data["logp"], dtype=torch.float32)
        adv = torch.tensor(data["adv"], dtype=torch.float32)
        ret = torch.tensor(data["ret"], dtype=torch.float32)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        stats = {}
        for _ in range(self.epochs):
            order = torch.from_numpy(self.rng.permutation(len(x)))
            for start in range(0, len(x), self.batch):
                i = order[start:start + self.batch]
                logp_all = self.distribution(x[i], mask[i])
                logp = logp_all.gather(1, action[i, None])[:, 0]
                ratio = (logp - old[i]).exp()
                surrogate = torch.min(
                    ratio * adv[i], ratio.clamp(1 - self.clip, 1 + self.clip) * adv[i])
                probs = logp_all.exp()
                entropy = -(probs * logp_all.masked_fill(~mask[i], 0)).sum(1).mean()
                value_loss = ((self.critic(x[i])[:, 0] - ret[i]) ** 2).mean()
                loss = -surrogate.mean() + 0.5 * value_loss - self.entropy * entropy
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [*self.actor.parameters(), *self.critic.parameters()], 0.5,
                    error_if_nonfinite=True)
                self.optimizer.step()
                stats = {"loss": float(loss.detach()), "entropy": float(entropy.detach()),
                         "clip_fraction": float(((ratio - 1).abs() > self.clip).float().mean())}
        self.updates += 1
        for target, source in zip(self.weights, self.actor.parameters(), strict=True):
            np.copyto(target, source.detach().numpy())
        return stats

    def save(self, path):
        np.savez_compressed(path, *self.weights)
