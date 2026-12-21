"""Adaptations of GIBO/ARS, BO-Arena VanillaBO and BoTorch's discrete MF-KG.
See docs/methods.md for sources, settings and benchmark-specific changes.
"""
import torch
from botorch import fit_gpytorch_mll
from botorch.acquisition import (
    LogExpectedImprovement, PosteriorMean, qLogExpectedImprovement, qLogNoisyExpectedImprovement,
)
from botorch.acquisition.cost_aware import InverseCostWeightedUtility
from botorch.acquisition.knowledge_gradient import qMultiFidelityKnowledgeGradient
from botorch.acquisition.fixed_feature import FixedFeatureAcquisitionFunction
from botorch.acquisition.utils import project_to_target_fidelity
from botorch.models import SingleTaskGP, SingleTaskMultiFidelityGP
from botorch.models.deterministic import GenericDeterministicModel
from botorch.optim import optimize_acqf, optimize_acqf_mixed
from gpytorch.constraints import Interval, GreaterThan
from gpytorch.kernels import ScaleKernel, RBFKernel
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.mlls import ExactMarginalLogLikelihood
from gpytorch.priors import NormalPrior

from .gradient import GradientInformation, projected_step
from .search import data, local_bounds


def ars(book, center, smoke):
    price = book.problem.costs[0]
    for _ in book.rounds(3 * price):
        n = min(2 if smoke else 8, (book.remaining // price - 1) // 2)
        # Draw on the CPU so a seed gives the same perturbations on every device.
        directions = torch.randn(n, len(center), dtype=center.dtype).to(center)
        rewards = center.new_tensor([
            [book.evaluate((center + s*.02*v).clamp(0, 1), 0, "perturbation")
             for v in directions] for s in (1, -1)])
        top = rewards.amax(0).argsort(descending=True)[:4]
        plus, minus = rewards[:, top]
        std = rewards[:, top].std()
        if std > 0:
            center = (center + .025*((plus-minus) @ directions[top]) / (len(top)*std)).clamp(0, 1)
        book.evaluate(center, 0, "iterate")
        if smoke:
            break


def gibo(book, center, smoke):
    price = book.problem.costs[0]
    spatial = RBFKernel(ard_num_dims=len(center), lengthscale_constraint=Interval(.01, .3))
    kernel = ScaleKernel(spatial, outputscale_constraint=GreaterThan(.001),
                         outputscale_prior=NormalPrior(2., 1.)).to(center)
    kernel.outputscale = 2.
    likelihood = GaussianLikelihood().to(center)
    likelihood.noise = .5
    likelihood.requires_grad_(False)
    prior_mean = None
    iteration = 0
    for _ in book.rounds(2 * price):
        X, y = data(book, center.device)
        X, y = X[-20:, :-1], y[-20:]
        # The upstream RL prior assumes rewards divided by 500.
        offset, scale = (y.mean(), y.std().clamp_min(1e-8)) if book.problem.name == "rosenbrock" else (0, 1)
        gp = SingleTaskGP(X, (y-offset)/scale, covar_module=kernel,
                          likelihood=likelihood, mean_module=prior_mean, outcome_transform=None)
        prior_mean = gp.mean_module
        if len(X) == 20:
            kernel.requires_grad_(True)
            prior_mean.requires_grad_(True)
            fit_gpytorch_mll(ExactMarginalLogLikelihood(likelihood, gp))
        gp.eval().requires_grad_(False)

        def posterior():
            inputs, targets = data(book, center.device)
            return GradientInformation(gp, center, inputs[-20:, :-1],
                                       (targets[-20:]-offset)/scale, (price,), trace=True)

        for _ in range(min(1 if smoke else 8, book.remaining // price - 1)):
            candidate, _ = optimize_acqf(
                posterior(), local_bounds(center), q=1, num_restarts=1 if smoke else 5,
                raw_samples=4 if smoke else 64,
                options={"nonnegative": True, "batch_limit": 5})
            book.evaluate(candidate, 0, "probe")
        lr = .8 if iteration < 3 else .3
        center = projected_step(center, posterior().mean, lr * spatial.lengthscale.flatten())
        book.evaluate(center, 0, "iterate")
        iteration += 1
        if smoke:
            break


def unit_bounds(d, device=None):
    return torch.tensor([[0.] * d, [1.] * d], dtype=torch.double, device=device)


def fitted(gp, smoke):
    options = {"optimizer_kwargs": {"options": {"maxiter": 4}}} if smoke else {}
    fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp), **options)
    return gp.eval()


LOGEI_OPTIMIZER = dict(q=1, num_restarts=5, raw_samples=20)
IMPROVEMENT = {
    "LogEI": LogExpectedImprovement,
    "qLogEI": qLogExpectedImprovement,
    "qLogNEI": qLogNoisyExpectedImprovement,
}


def logei(book, smoke, method="LogEI", device=None):
    for _ in book.rounds(book.problem.costs[0]):
        X, y = data(book, device)
        X = X[:, :-1]
        gp = fitted(SingleTaskGP(X, y), smoke)
        # Both benchmarks maximize utility. SingleTaskGP returns a posterior in
        # the original utility units, including when loss has been negated.
        kwargs = {"X_baseline": X} if method == "qLogNEI" else {"best_f": y.max()}
        acq = IMPROVEMENT[method](model=gp, **kwargs)
        x, _ = optimize_acqf(acq, bounds=unit_bounds(X.size(1), X.device), **LOGEI_OPTIMIZER)
        book.evaluate(x, 0, "query")
        if smoke:
            break


def mfbo(book, smoke, device=None):
    p = book.problem
    levels = [1., .5] if len(p.costs) == 2 else [1., .75, .5]
    f = torch.tensor(levels, dtype=torch.double, device=device)
    costs = f.new_tensor(p.costs)
    utility = InverseCostWeightedUtility(cost_model=GenericDeterministicModel(
        lambda x: costs[(x[..., -1:] - f).abs().argmin(-1)].unsqueeze(-1)))
    bounds = unit_bounds(p.d + 1, device)

    def model():
        x, y = data(book, device)
        x[:, -1] = f[x[:, -1].long()]
        return fitted(SingleTaskMultiFidelityGP(x, y, data_fidelities=[p.d]), smoke)

    def recommend(gp, final=False):
        pm = FixedFeatureAcquisitionFunction(PosteriorMean(gp), p.d+1, [p.d], [1.])
        return optimize_acqf(pm, bounds[:, :-1], q=1, num_restarts=2 if smoke else 10,
                             raw_samples=4 if smoke else (512 if final else 1024),
                             options={"batch_limit": 5 if final else 10,
                                      "maxiter": 4 if smoke else 200})

    for remaining in book.rounds(p.costs[0]):
        if remaining < p.costs[0] + min(p.costs):
            x, _ = recommend(model(), final=True)
            book.evaluate(x, 0, "recommendation")
            continue
        gp = model()
        _, current = recommend(gp)
        kg = qMultiFidelityKnowledgeGradient(
            model=gp, num_fantasies=2 if smoke else 128, current_value=current.detach(),
            cost_aware_utility=utility,
            project=lambda X: project_to_target_fidelity(X, target_fidelities={p.d: 1.}))
        # Same greedy batch construction as optimize_acqf_mixed(q=4), with a
        # shrinking feasible set and no redundant final joint-value evaluation.
        batch = []
        left = book.remaining - p.costs[0]
        for _ in range(1 if smoke else 4):
            choices = [{p.d: s} for s, c in zip(levels, p.costs) if c <= left]
            if not choices:
                break
            if batch:
                kg.set_X_pending(torch.cat(batch))
            x, _ = optimize_acqf_mixed(
                kg, bounds, q=1, fixed_features_list=choices, num_restarts=2 if smoke else 5,
                raw_samples=4 if smoke else 128,
                options=({"maxiter": 3, "num_inner_restarts": 2, "raw_inner_samples": 4}
                         if smoke else {"batch_limit": 5, "maxiter": 200}))
            batch.append(x.detach())
            left -= p.costs[levels.index(x[0, -1].item())]
        for x in batch:
            book.evaluate(x[0, :-1], levels.index(x[0, -1].item()), "query")
        if smoke:
            x, _ = recommend(model(), final=True)
            book.evaluate(x, 0, "recommendation")
            break


BASELINES = {"MFBO": mfbo, "GIBO": gibo, "LogEI": logei, "ARS": ars}
