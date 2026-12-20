import pytest
import torch

from cages.gradient import GradientInformation, projected_step
from cages.ledger import Ledger
from cages.models import make_model, fit, MODELS


@pytest.mark.parametrize("name", MODELS)
def test_information(name):
    torch.manual_seed(42)
    X = torch.rand(12, 4, dtype=torch.double)
    X[:, -1] = torch.arange(12) % 3
    y = 5 + 3 * torch.sin(X[:, 1] * 4) + X[:, -1]
    model = fit(make_model(X, y, name), maxiter=12)
    center = X[:1].clone()
    acq = GradientInformation(model, center, X, model.train_targets, (10, 2, 1))
    # Independent differences of BoTorch posterior in original output units.
    eps = 2e-5
    h = eps * torch.eye(4, dtype=X.dtype)[:3]
    probe = X[4:5].clone()
    probe[0, 0] += .13
    pts = torch.cat([center + h, center - h, probe])
    p = model.posterior(pts)
    scale = model.outcome_transform.stdvs.item()
    mu = p.mean.flatten() / scale
    K = p.distribution.covariance_matrix / scale**2
    I = torch.eye(3, dtype=X.dtype)
    D = torch.cat([I, -I, I[:, :1]*0], 1) / (2*eps)
    torch.testing.assert_close(acq.mean.flatten(), D @ mu, atol=2e-5, rtol=2e-4)
    torch.testing.assert_close(acq.cov, D @ K @ D.T, atol=2e-5, rtol=2e-4)
    c, v = acq.conditional(probe)
    torch.testing.assert_close(c[:, 0], D @ K[:, -1], atol=2e-6, rtol=2e-4)
    torch.testing.assert_close(v[0], K[-1, -1] + acq.noise)
    after = acq.cov - c @ c.T / v
    expected = (torch.logdet(acq.cov) - torch.logdet(after)) / 4
    torch.testing.assert_close(acq(probe[None])[0], expected)
    u = probe[:, :-1].requires_grad_()
    assert torch.autograd.gradcheck(lambda t: acq(torch.cat([t, probe[:, -1:]], 1)[None]), u)


def test_budget_and_incumbent():
    class Problem:
        costs = (10, 1)
        def __call__(self, x, level):
            return x.item()

    b = Ledger(Problem(), 21)
    for level, v in [(0, .1), (1, 1.), (0, .7)]:
        b.evaluate(torch.tensor([v]), level, "probe")
    assert b.best == pytest.approx(.7)
    with pytest.raises(ValueError):
        b.evaluate(torch.tensor([0.]), 1, "probe")
    assert b.spent == 21 and len(b.rows) == 3


def test_projection():
    x = torch.tensor([0., .99])
    assert projected_step(x, torch.zeros(2), .05).equal(x)
    assert projected_step(x, torch.tensor([-1., 1.]), .05).equal(torch.tensor([0., 1.]))
