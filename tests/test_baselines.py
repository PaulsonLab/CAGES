import torch
from botorch.models import SingleTaskGP
from gpytorch.kernels import RBFKernel, ScaleKernel

from cages.baselines import ars
from cages.gradient import GradientInformation
from cages.ledger import Ledger


def test_trace_reduction_equals_explicit_conditioning():
    torch.manual_seed(4)
    X = torch.rand(6, 3, dtype=torch.double)
    gp = SingleTaskGP(X, X[:, :1], covar_module=ScaleKernel(RBFKernel(ard_num_dims=3)),
                      outcome_transform=None)
    gp.eval().requires_grad_(False)
    original = GradientInformation(gp, X[0], X, X[:, 0], (10,), trace=True)
    z = X[3] + .04
    extended = torch.cat([X, z[None]])
    updated = GradientInformation(gp, X[0], extended, extended[:, 0], (10,), trace=True)
    torch.testing.assert_close(original(z[None, None])[0], (original.cov-updated.cov).trace())


def test_ars_update_and_tail():
    class Linear:
        costs = (10,)
        def __call__(self, x, level):
            return x[0]

    book = Ledger(Linear(), 180)
    x = torch.full((3,), .5, dtype=torch.double)
    book.evaluate(x, 0, "initial")
    torch.manual_seed(3)
    ars(book, x, smoke=False)
    assert len(book.rows) == 18 and book.spent == 180
    points = torch.tensor([r["x"] for r in book.rows], dtype=torch.double)
    plus, minus = points[1:9], points[9:17]
    torch.testing.assert_close(plus+minus, (2*x).expand_as(plus))
    elite = (plus[:, 0] - x[0]).abs().topk(4).indices
    sd = torch.cat([plus[elite, 0], minus[elite, 0]]).std()
    delta = (plus[elite] - x)/.02
    expected = x + .025 * (.04 * delta[:, :1] * delta).mean(0) / sd
    torch.testing.assert_close(points[-1], expected)
    # The next update with a short budget can afford only one direction.
    book = Ledger(Linear(), 39)
    ars(book, x, smoke=False)
    assert len(book.rows) == 3 and book.remaining == 9


def test_logei_uses_cages_optimizer(monkeypatch):
    from cages import baselines
    from cages.benchmarks import initialize, PROBLEMS
    from cages.run import protocol
    import pytest

    def check(acq, **kwargs):
        assert isinstance(acq, baselines.LogExpectedImprovement)
        assert acq.best_f.item() == book.best
        bounds = kwargs.pop("bounds")
        assert bounds.cpu().equal(baselines.unit_bounds(12))
        assert kwargs == {"q": 1, "num_restarts": 5, "raw_samples": 20}
        return bounds[:1], None

    monkeypatch.setattr(baselines, "optimize_acqf", check)
    book = Ledger(PROBLEMS["rosenbrock"], 60)
    initialize(book, "LogEI", 10)
    baselines.logei(book, smoke=False)
    assert book.spent == 60 and len(book.rows) == 6
    with pytest.raises(ValueError, match="Superseded"):
        protocol({"config": "LogEI", "code": "old"})


def test_qlogei_observed_threshold_and_settings(monkeypatch):
    from cages import baselines
    from cages.benchmarks import initialize, PROBLEMS
    from cages.run import optimize, schedule
    from botorch.acquisition.logei import qLogExpectedImprovement

    book = Ledger(PROBLEMS["rosenbrock"], 60)
    reference = Ledger(PROBLEMS["rosenbrock"], 60)
    initialize(reference, "LogEI", 10)

    def check(acq, **kwargs):
        assert type(acq) is qLogExpectedImprovement
        assert acq.best_f.item() == reference.best == max(r["value"] for r in book.rows)
        assert acq.best_f.dtype == torch.double and acq.best_f.item() < 0
        assert kwargs.pop("bounds").cpu().equal(baselines.unit_bounds(12))
        assert kwargs == {"q": 1, "num_restarts": 5, "raw_samples": 20}
        return torch.zeros(1, 12, dtype=torch.double), None

    monkeypatch.setattr(baselines, "optimize_acqf", check)
    optimize(next(schedule(1, ["rosenbrock"], ["qLogEI"], seeds=[10])), book)
    assert book.spent == 60
    assert all(r["level"] == 0 for r in book.rows)


def test_legacy_noisy_ei_checkpoint(tmp_path):
    import pytest
    from cages.run import schedule, location, save, complete
    from cages.baselines import LOGEI_OPTIMIZER
    cfg = next(schedule(1, ["rosenbrock"], ["LogEI"]))
    path = location(tmp_path, cfg) / "attempt-0001"
    path.mkdir(parents=True)
    save(path/"config.json", dict(**cfg, code="older", optimizer=LOGEI_OPTIMIZER,
                                  acquisition="qLogNoisyExpectedImprovement"))
    save(path/"complete.json", {})
    assert complete(tmp_path, dict(cfg, config="qLogNEI"))
    with pytest.raises(ValueError, match="config"):
        complete(tmp_path, cfg)
