"""Paper section IV. Unit-cube inputs, zero-based tasks, larger is better."""
from dataclasses import dataclass, replace
import math
import numpy as np
import torch
from gymnasium.envs.classic_control.cartpole import CartPoleEnv
from gymnasium.wrappers import TimeLimit


def horizon(tau):
    if not math.isfinite(tau) or tau <= 0 or not math.isfinite(10 / tau) or round(10 / tau) < 1:
        raise ValueError("tau must give at least one step in ten seconds")
    return round(10 / tau)


def episodes(tau):
    return ((100, tau, horizon(tau)), (40, 2*tau, horizon(2*tau)), (10, tau, horizon(tau)))


EPISODES = episodes(.02)


class TimedCartPole(CartPoleEnv):
    def __init__(self, tau=.02, **kwargs):
        super().__init__(**kwargs)
        if not math.isfinite(tau) or tau <= 0:
            raise ValueError("tau must be finite and positive")
        self.tau = tau


def cartpole_env(tau=.02):
    return TimeLimit(TimedCartPole(tau), max_episode_steps=horizon(tau))


def reward(params, level, settings=EPISODES):
    count, tau, horizon = settings[level]
    env = cartpole_env(tau)
    w = params.tolist()
    total = 0
    try:
        for seed in range(count):
            obs, _ = env.reset(seed=seed)
            for _ in range(horizon):
                a, b, c, d = obs.tolist()
                h1 = max(0., w[0]*a + w[1]*b + w[2]*c + w[3]*d)
                h2 = max(0., w[4]*a + w[5]*b + w[6]*c + w[7]*d)
                action = int(w[8]*h1 + w[9]*h2 > 0)
                obs, r, done, truncated, _ = env.step(action)
                total += r
                if done or truncated:
                    break
    finally:
        env.close()
    return total / (count * horizon)


@dataclass(frozen=True)
class Benchmark:
    name: str
    d: int
    costs: tuple
    budget: int
    n_target: int
    tau: float = .02

    def __call__(self, x, level):
        if x.numel() != self.d or level not in range(len(self.costs)):
            raise ValueError("Invalid design")
        if self.name == "cartpole":
            return reward(2*x - 1, level, episodes(self.tau))
        a, b = 2*x[:-1], 2*x[1:]
        loss = 100*(b - a.square()).square() + (a - 1).square()
        if level == 1:
            loss += .1*torch.sin(10*a + 5*b)
        return -loss.sum()

    def display(self, value):
        return value * (horizon(self.tau) if self.name == "cartpole" else -1)


PROBLEMS = {
    "rosenbrock": Benchmark("rosenbrock", 12, (10, 1), 400, 5),
    "cartpole": Benchmark("cartpole", 10, (10, 2, 1), 300, 10),
}


def problem_for(cfg):
    problem = PROBLEMS[cfg["benchmark"]]
    if problem.name == "cartpole":
        problem = replace(problem, tau=cfg.get("tau", .02))
        episodes(problem.tau)  # Check both time steps before starting a run.
    return problem


def lhs(n, d, seed):
    # Classical randomized Latin hypercube, matching pyDOE2's default.
    rng = np.random.RandomState(seed)
    strata = (np.arange(n)[:, None] + rng.rand(n, d)) / n
    return torch.from_numpy(np.column_stack([rng.permutation(col) for col in strata.T]))


def initial_design(p, method, seed):
    cart = p.name == "cartpole"
    start = np.full(p.d, .75) if cart else .2 + .6*np.random.RandomState(seed).rand(p.d)
    center = torch.from_numpy(start)
    design = [] if method == "ARS" else [(x, 0) for x in lhs(p.n_target - 1, p.d, seed)]
    if method in ("CAGES", "MFBO"):
        if cart:
            points = [x for x, _ in design] + [center]
            design.extend((x, k) for k in (1, 2) for x in points)
        else:
            design.extend((x, 1) for x in lhs(5, p.d, seed+10))
    elif cart and method != "ARS":
        design.extend((x, 0) for x in lhs(3, p.d, seed+30))
    design.append((center, 0))
    return design


def initialize(book, method, seed):
    design = initial_design(book.problem, method, seed)
    if sum(book.problem.costs[k] for _, k in design) > book.remaining:
        raise ValueError("Budget cannot cover initialization")
    for x, k in design:
        book.evaluate(x, k, "initial")
    return design[-1][0]
