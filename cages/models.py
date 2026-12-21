"""Exact GPs on [0,1]^d with an unscaled, zero-based source in the last column."""
import torch
from botorch import fit_gpytorch_mll
from botorch.models import MixedSingleTaskGP, MultiTaskGP, SingleTaskGP
from botorch.models.transforms.outcome import Standardize
from gpytorch.constraints import GreaterThan
from gpytorch.kernels import RBFKernel, ScaleKernel, Kernel
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.mlls import ExactMarginalLogLikelihood

MODELS = ("MixedSingleTaskGP", "MultiTaskGP", "LVGP", "LMGP")
DEVICES = ("auto", "cuda", "cpu")


def resolve_device(name="auto"):
    """Name a device, or pass "auto" for the first CUDA GPU when one is available."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but no CUDA GPU is available")
    return device


class SourceKernel(Kernel):
    """Unit latent length scale, CAGES (5). Only one qualitative factor."""

    def __init__(self, levels, mapped):
        super().__init__()
        self.mapped = mapped
        if mapped:
            # Oune & Bostanabad's grouped one-hot prior and linear map.
            self.register_buffer("design", torch.eye(levels))
            self.A = torch.nn.Parameter(.2 * torch.randn(levels, 2))
        else:
            # Zhang et al. remove translation and rotation from the fit.
            self.distance = torch.nn.Parameter(torch.tensor(.25))
            self.other = torch.nn.Parameter(.2 * torch.randn(levels - 2, 2))

    def positions(self):
        if self.mapped:
            return self.design @ self.A
        zero = self.distance.new_zeros(())
        first = torch.stack([zero, zero, self.distance, zero]).reshape(2, 2)
        return torch.cat((first, self.other))

    def forward(self, x1, x2, diag=False, **kwargs):
        z = self.positions()
        a, b = z[x1[..., -1].long()], z[x2[..., -1].long()]
        delta = a - b if diag else a.unsqueeze(-2) - b.unsqueeze(-3)
        return (-delta.square().sum(-1)).exp()


def rbf(**kwargs):
    return RBFKernel(lengthscale_constraint=GreaterThan(1e-4), **kwargs)


def fit(model, maxiter=75):
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_mll(mll, optimizer_kwargs={"options": {"maxiter": maxiter}})
    return model.eval().requires_grad_(False)


def make_model(x, y, name=MODELS[0]):
    x, y = x.double(), y.double().reshape(-1, 1)
    levels = x[:, -1].unique()
    if not torch.equal(levels, torch.arange(len(levels)).to(x)):
        raise ValueError("Expected contiguous source IDs starting at zero")
    kwargs = dict(outcome_transform=Standardize(m=1),
                  likelihood=GaussianLikelihood(noise_constraint=GreaterThan(1e-4)))
    if name == MODELS[0]:
        return MixedSingleTaskGP(x, y, cat_dims=[-1], cont_kernel_factory=rbf, **kwargs).to(x)
    d = x.shape[-1] - 1
    base = ScaleKernel(rbf(ard_num_dims=d), active_dims=list(range(d)))
    if name == "MultiTaskGP":
        return MultiTaskGP(x, y, task_feature=d, covar_module=base, **kwargs).to(x)
    if name in ("LVGP", "LMGP") and len(levels) >= 2:
        kernel = base * SourceKernel(len(levels), mapped=name == "LMGP")
        return SingleTaskGP(x, y, covar_module=kernel, **kwargs).to(x)
    raise ValueError(name)
