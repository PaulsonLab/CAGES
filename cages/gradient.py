"""Condition a target gradient on noisy scalar observations (CAGES II-C, III-B)."""
import torch
from botorch.acquisition import AcquisitionFunction
from botorch.models import MixedSingleTaskGP
from linear_operator.utils.cholesky import psd_safe_cholesky


class GradientInformation(AcquisitionFunction):
    """q=1 information at a fixed target. All moments here use training units."""

    def __init__(self, model, center, X, y, costs, trace=False):
        super().__init__(model)
        self.trace = trace
        self.costs = X.new_tensor(costs)
        self.center = center.reshape(1, -1)
        self.X = X
        self.kernel = model.covar_module
        self.d = center.numel() - int(not trace)
        if not trace and self.center[0, -1] != 0:
            raise ValueError("Gradient center must be on the primary task")
        self.noise = model.likelihood.noise.reshape(())
        self.L = psd_safe_cholesky(self.kernel(X).to_dense() +
                                   self.noise * torch.eye(len(X), dtype=X.dtype, device=X.device))
        # Whiten the gradient/training cross-covariance and the residual.
        self.W = self.whiten(self.derivative(X).T)
        self.mean = self.W.T @ self.whiten((y.reshape(-1) - model.forward(X).mean)[:, None])
        prior = torch.diag(self.weights(self.center).flatten())
        self.cov = prior - self.W.T @ self.W
        self.G = psd_safe_cholesky(self.cov)

    def whiten(self, rhs):
        return torch.linalg.solve_triangular(self.L, rhs, upper=False)

    def weights(self, x):
        """Sum k_j(center,x) / lengthscale_j^2 for terms containing an RBF."""
        if isinstance(self.model, MixedSingleTaskGP):
            add, prod = self.kernel.kernels
            cont = add.base_kernel.kernels[0]
            return (add.outputscale * cont(self.center, x).to_dense().T / cont.lengthscale.square()
                    + prod(self.center, x).to_dense().T /
                    prod.base_kernel.kernels[0].lengthscale.square())
        spatial = self.kernel if self.trace else self.kernel.kernels[0]
        return self.kernel(self.center, x).to_dense().T / spatial.base_kernel.lengthscale.square()

    def derivative(self, x):
        return ((x[:, :self.d] - self.center[:, :self.d]) * self.weights(x)).T

    def conditional(self, x):
        a = self.whiten(self.kernel(self.X, x).to_dense())
        cross = self.derivative(x) - self.W.T @ a
        variance = self.kernel(x, diag=True) + self.noise - a.square().sum(0)
        return cross, variance.clamp_min(self.noise)

    def forward(self, X):
        if X.shape[-2] != 1:
            raise ValueError("Expected q=1")
        x = X.reshape(-1, X.shape[-1])
        cross, variance = self.conditional(x)
        if self.trace:
            gain = cross.square().sum(0) / variance
        else:
            # Matrix determinant lemma for cov - cross cross^T / variance.
            z = torch.linalg.solve_triangular(self.G, cross, upper=False)
            ratio = z.square().sum(0) / variance
            if (ratio > 1 + 1e-7).any():
                raise ArithmeticError("Invalid conditional gradient covariance")
            gain = -0.5 * torch.log1p(-ratio.clamp_max(1 - torch.finfo(x.dtype).eps))
            gain = gain / self.costs[x[:, -1].long()]
        return gain.reshape(X.shape[:-2])


def projected_step(x, gradient, step):
    return (x + step * torch.nn.functional.normalize(gradient.flatten(), dim=0)).clamp(0, 1)
