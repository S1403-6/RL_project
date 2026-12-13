"""Simulator processes. They run the policy with numpy, so they need no torch."""
import random
from multiprocessing import Process, Pipe
import numpy as np
from imitation.env import Env
from imitation.obs import vector, to_command, OBS_DIM
from data import worlds

PRACTICE_SEEDS = (1000, 90000)      # never the dataset's seeds (0..166) or the new-world test (100000+)


def mean_action(weights, obs):
    x = obs
    for w, b in weights[:-1]:
        x = np.tanh(x @ w + b)
    w, b = weights[-1]
    return x @ w + b


def drive(env, policy, scenario, seed):
    """One episode with policy(features) -> (v, w). -> result dict"""
    features, outcome, turns = env.reset(scenario, seed), None, []
    while outcome is None:
        v, w = policy(features)
        turns.append(w)
        features, outcome = env.step(v, w)
    shortest = max(env.direct - 0.25, 0.1)
    return {"scenario": scenario, "seed": seed, "outcome": outcome,
            "time_s": env.steps * 0.05, "path_m": env.path,
            # success weighted by path length: 1 = reached the goal by the straight line
            "spl": shortest / max(env.path, shortest) if outcome == "success" else 0.0,
            "min_clearance_m": env.min_clearance,
            "turn_change": float(np.mean(np.abs(np.diff(turns)))) if len(turns) > 1 else 0.0}


def as_policy(weights):
    return lambda f: to_command(mean_action(weights, vector(f)))


def _work(pipe, seed):
    rng = random.Random(seed)
    noise = np.random.default_rng(seed)
    env, obs = Env(), None
    while True:
        message = pipe.recv()
        if message[0] == "stop":
            return
        if message[0] == "eval":
            _, weights, jobs = message
            tester = Env()
            pipe.send([drive(tester, as_policy(weights), s, k) for s, k in jobs])
            tester.world.close()
            continue
        _, weights, log_std, steps = message
        keys = ("obs", "act", "next_obs", "term", "trunc")
        data = {k: [] for k in keys}
        finished = []
        std = np.exp(log_std)
        for _ in range(steps):
            if obs is None:
                obs = vector(env.reset(rng.choice(worlds.STATIC), rng.randrange(*PRACTICE_SEEDS)))
            mean = mean_action(weights, obs)
            eps = noise.standard_normal(2)
            # the clipped action is the action: the discriminator must see what was executed
            act = np.clip(mean + std * eps, -1.0, 1.0).astype(np.float32)
            features, outcome = env.step(*to_command(act))
            nxt = vector(features) if features else np.zeros(OBS_DIM, np.float32)
            data["obs"].append(obs)
            data["act"].append(act)
            data["next_obs"].append(nxt)
            data["term"].append({"success": 1, "collision": 2}.get(outcome, 0))   # 0: goes on
            data["trunc"].append(outcome == "timeout")
            if outcome:
                finished.append(outcome)
                obs = None
            else:
                obs = nxt
        out = {k: np.array(v) for k, v in data.items()}
        out["trunc"][-1] = out["term"][-1] == 0          # batch boundary: bootstrap from next_obs
        pipe.send((out, finished))


class Workers:
    def __init__(self, n, seed):
        self.pipes, self.processes = [], []
        for i in range(n):
            here, there = Pipe()
            p = Process(target=_work, args=(there, seed * 1000 + i), daemon=True)
            p.start()
            self.pipes.append(here)
            self.processes.append(p)

    def collect(self, weights, log_std, steps):
        for pipe in self.pipes:
            pipe.send(("collect", weights, log_std, steps // len(self.pipes)))
        parts = [pipe.recv() for pipe in self.pipes]
        data = {k: np.concatenate([p[0][k] for p in parts]) for k in parts[0][0]}
        return data, [o for p in parts for o in p[1]]

    def evaluate(self, weights, jobs):
        n = len(self.pipes)
        for i, pipe in enumerate(self.pipes):
            pipe.send(("eval", weights, jobs[i::n]))
        return [r for pipe in self.pipes for r in pipe.recv()]

    def stop(self):
        for pipe in self.pipes:
            pipe.send(("stop",))
        for p in self.processes:
            p.join()
