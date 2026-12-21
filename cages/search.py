"""Algorithm 1. The last point in the initial design is the current iterate."""
import torch
from botorch.optim import optimize_acqf_mixed
from .gradient import GradientInformation, projected_step
from .models import make_model, fit, MODELS


def data(book, device=None):
    x = torch.tensor([r["x"] + [r["level"]] for r in book.rows], dtype=torch.double, device=device)
    y = torch.tensor([r["value"] for r in book.rows], dtype=torch.double, device=device)
    return x, y[:, None]


def local_bounds(x, radius=.1):
    return torch.stack((x - radius, x + radius)).clamp(0, 1)


def search(book, model_name=MODELS[0], smoke=False, refit="probe", device=None):
    """Fit on every primary move. By default also refit after each probe."""
    if refit not in ("probe", "outer"):
        raise ValueError(refit)
    p = book.problem
    X, y = data(book, device)
    center = X[-1]
    for _ in book.rounds(p.costs[0] + min(p.costs)):
        bounds = local_bounds(center)
        bounds[:, -1] = X.new_tensor([0, len(p.costs) - 1])

        def posterior(gp):
            standardized, _ = gp.outcome_transform(y)
            return GradientInformation(gp, center, X, standardized, p.costs)

        gp = fit(make_model(X, y, model_name), 4 if smoke else 75)
        info = posterior(gp)
        for _ in range(1 if smoke else p.d // 2):
            choices = [{p.d: float(i)} for i, c in enumerate(p.costs)
                       if c + p.costs[0] <= book.remaining]
            if not choices:
                break
            candidate, _ = optimize_acqf_mixed(
                info, bounds, q=1, fixed_features_list=choices,
                num_restarts=1 if smoke else 5,
                raw_samples=4 if smoke else (200 if p.d == 10 else 20),
                options={"maxiter": 3 if smoke else 50})
            book.evaluate(candidate[0, :-1], int(candidate[0, -1]), "probe")
            X, y = data(book, device)
            # Include the last probe in the fit used for the gradient step.
            if refit == "probe":
                gp = fit(make_model(X, y, model_name), 4 if smoke else 75)
            info = posterior(gp)
        x = projected_step(center[:-1], info.mean, .05)
        book.evaluate(x, 0, "iterate")
        X, y = data(book, device)
        center = X[-1]
        if smoke:
            break
