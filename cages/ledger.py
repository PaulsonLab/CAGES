"""Single accounting boundary for every method."""
from math import isfinite
from time import perf_counter


class Ledger:
    def __init__(self, problem, budget, save=lambda row: None, replay=(), prior_budgets=()):
        self.problem = problem
        self.caps = iter([*prior_budgets, budget])
        self.budget = next(self.caps)
        self.save = save
        self.replay = replay
        self.rows = []
        self.spent = 0
        self.best = None

    @property
    def remaining(self):
        return self.budget - self.spent

    def rounds(self, minimum):
        """Reproduce each earlier stopping decision before unlocking the next cap."""
        while True:
            while self.remaining >= minimum:
                yield self.remaining
            cap = next(self.caps, None)
            if cap is None:
                return
            self.budget = cap

    def evaluate(self, x, level, role):
        x = x.detach().flatten().cpu()
        if not 0 <= level < len(self.problem.costs) or not ((0 <= x) & (x <= 1)).all():
            raise ValueError("Invalid input or source")
        price = self.problem.costs[level]
        if price > self.remaining:
            raise ValueError("Insufficient budget")
        index = len(self.rows)
        row = dict(call=index + 1, x=x.tolist(), level=level, role=role,
                   cost=price, cumulative=self.spent + price)
        if index < len(self.replay):
            old = self.replay[index]
            if any(old[k] != v for k, v in row.items()):
                raise RuntimeError(f"Replay diverged at call {index + 1}")
            row = old
        else:
            start = perf_counter()
            value = float(self.problem(x, level))
            if not isfinite(value):
                raise ValueError("Nonfinite objective")
            row.update(value=value, seconds=perf_counter() - start)
            self.save(row)
        self.rows.append(row)
        self.spent += price
        if level == 0:
            self.best = row["value"] if self.best is None else max(self.best, row["value"])
        return row["value"]
