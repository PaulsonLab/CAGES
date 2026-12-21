import numpy as np
import pytest
import torch
from gymnasium.envs.classic_control.cartpole import CartPoleEnv
from cages.benchmarks import initialize, PROBLEMS, cartpole_env, EPISODES
from cages.ledger import Ledger
from cages.run import schedule, location, execute, attempts, history, read, provenance, arguments, complete
from cages.models import make_model
from cages.gradient import GradientInformation
from cages.benchmarks import problem_for, episodes


def test_rosenbrock():
    p = PROBLEMS["rosenbrock"]
    assert p(torch.full((12,), .5), 0) == 0
    u = torch.linspace(.1, .8, 12, dtype=torch.double)
    x = 2*u.numpy()
    loss = sum(100*(b-a*a)**2 + (a-1)**2 for a, b in zip(x, x[1:]))
    bias = .1 * sum(np.sin(10*a + 5*b) for a, b in zip(x, x[1:]))
    assert p(u, 0).item() == pytest.approx(-loss)
    assert p(u, 1).item() == pytest.approx(-loss-bias)


@pytest.mark.parametrize("count,tau,n", EPISODES)
def test_dynamics(count, tau, n):
    env = cartpole_env(tau)
    assert env.unwrapped.tau == tau and n*tau == 10
    base = CartPoleEnv()
    assert base.tau == .02
    np.testing.assert_array_equal(env.reset(seed=10)[0], base.reset(seed=10)[0])
    if tau == .02:
        for _ in range(40):
            obs, r, done, trunc, _ = env.step(1)
            reference = base.step(1)
            np.testing.assert_array_equal(obs, reference[0])
            assert (r, done, trunc) == reference[1:4]
            if done:
                break
        assert done
    else:
        before = env.unwrapped.state.copy()
        obs, reward, *_ = env.step(1)
        assert obs[0] == pytest.approx(before[0] + tau * before[1])
        assert reward == 1
    env.reset(seed=10)
    for step in range(n):
        env.unwrapped.state = np.zeros(4)
        _, r, done, trunc, _ = env.step(0)
        assert r == 1 and not done and trunc == (step == n-1)
    env.close()
    base.close()


@pytest.mark.parametrize("name,cost", [("cartpole", 130), ("rosenbrock", 55)])
def test_design(name, cost):
    p = PROBLEMS[name]
    b = Ledger(p, p.budget)
    initialize(b, "CAGES", 10)
    assert b.spent == cost and b.rows[-1]["level"] == 0
    assert sum(r["level"] == 0 for r in b.rows) == p.n_target


def test_schedule(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["run", "@configs/all.args", "--smoke"])
    _, jobs = arguments()
    assert len({location(tmp_path, job) for job in jobs}) == 16
    assert arguments(analysis=True)[1] == jobs
    monkeypatch.setattr("sys.argv", ["run", "@configs/paper.args"])
    _, jobs = arguments()
    assert len(jobs) == 100
    assert {job["refit"] for job in jobs if job["config"] == "LVGP"} == {"probe"}
    assert arguments(analysis=True)[1] == jobs
    monkeypatch.setattr("sys.argv", ["run", "@configs/paper.args", "--seed", "3", "3", "9"])
    assert len(arguments()[1]) == 20


@pytest.mark.parametrize("flags", [
    "--budget 54", "--workers 0", "--seed -1", "--extend-from 80 --budget 70",
    "--method GIBO --model LVGP", "--benchmark cartpole --tau 0", "--tau .1",
])
def test_invalid_options(monkeypatch, flags):
    monkeypatch.setattr("sys.argv", ["run", *flags.split()])
    with pytest.raises(SystemExit):
        arguments()


def test_custom_tau(tmp_path):
    cfg = next(schedule(1, ["cartpole"], ["ARS"], budgets={"cartpole": 10}, tau=.025))
    problem = problem_for(cfg)
    assert episodes(problem.tau) == ((100, .025, 400), (40, .05, 200), (10, .025, 400))
    assert problem.display(.5) == 200
    assert execute(tmp_path, cfg, provenance()) == "completed"
    with pytest.raises(ValueError, match="tau"):
        complete(tmp_path, dict(cfg, tau=.02))
    assert CartPoleEnv().tau == .02


def test_replay_and_seed(tmp_path, monkeypatch):
    cfg = next(schedule(1, ["rosenbrock"], ["MixedSingleTaskGP"], smoke=True))
    source = provenance()
    original = Ledger.evaluate

    def stop(self, *args):
        if len(self.rows) == 11:
            raise RuntimeError("injected failure")
        return original(self, *args)

    with monkeypatch.context() as m:
        m.setattr(Ledger, "evaluate", stop)
        assert execute(tmp_path, cfg, source).startswith("failed")
    assert execute(tmp_path, cfg, source) == "completed"
    assert execute(tmp_path, cfg, source) == "skipped"
    first, second = attempts(location(tmp_path, cfg))
    assert (first/"failed.json").exists()
    assert read(second/"complete.json")["replayed"] == 11
    assert history(first) == history(second)[:11]
    other = tmp_path / "other"
    assert execute(other, cfg, source) == "completed"
    def signature(a):
        return [(r["x"], r["level"], r["value"], r["cumulative"]) for r in history(a)]
    assert signature(second) == signature(attempts(location(other, cfg))[0])


def test_encoding():
    x = torch.rand(8, 3, dtype=torch.double)
    y = x[:, 0]
    with pytest.raises(ValueError):
        make_model(x, y)
    x[:, -1] = torch.arange(8) % 3
    lv = make_model(x, y, "LVGP").covar_module.kernels[1]
    lm = make_model(x, y, "LMGP").covar_module.kernels[1]
    assert lv.positions()[0].norm() == lv.positions()[1, 1] == 0
    assert torch.equal(lm.positions(), lm.design @ lm.A)
    with pytest.raises(ValueError):
        GradientInformation(make_model(x, y), x[1], x, y, (10, 2, 1))


@pytest.mark.parametrize("cadence,sizes", [("probe", [10, 11]), ("outer", [10])])
def test_refit_includes_last_probe(cadence, sizes, monkeypatch):
    from cages import search
    from cages.run import optimize
    cfg = next(schedule(1, ["rosenbrock"], ["MixedSingleTaskGP"], smoke=True, refit=cadence))
    fitted_sizes = []
    actual = search.fit

    def track(model, limit):
        fitted_sizes.append(len(model.train_targets))
        return actual(model, limit)

    monkeypatch.setattr(search, "fit", track)
    book = Ledger(PROBLEMS["rosenbrock"], 400)
    optimize(cfg, book)
    assert fitted_sizes == sizes
    assert book.rows[-1]["role"] == "iterate"


def test_extend_short_batches(tmp_path, monkeypatch):
    cfg = next(schedule(1, ["rosenbrock"], ["ARS"], seeds=[7], budgets={"rosenbrock": 40}))
    original = type(PROBLEMS["rosenbrock"]).__call__
    calls = []

    def count(problem, x, level):
        calls.append(x)
        return original(problem, x, level)

    monkeypatch.setattr(type(PROBLEMS["rosenbrock"]), "__call__", count)
    prefix = []
    for cap in (40, 90, 120):
        if prefix:
            cfg = dict(cfg, extend_from=cfg["budget"], budget=cap)
        assert execute(tmp_path, cfg, provenance()) == "completed"
        folder = attempts(location(tmp_path, cfg))[0]
        assert read(folder/"complete.json")["replayed"] == len(prefix)
        assert history(folder)[:len(prefix)] == prefix
        prefix = history(folder)
        assert len(calls) == len(prefix) == cap//10
        assert prefix[-1]["role"] == "iterate"
    assert read(folder/"config.json")["prior_budgets"] == [40, 90]
    with pytest.raises(ValueError, match="extend_from"):
        complete(tmp_path, dict(cfg, extend_from=40))


def test_device_selection(monkeypatch):
    from cages.models import resolve_device
    assert resolve_device("cpu") == torch.device("cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device() == torch.device("cpu")
    with pytest.raises(RuntimeError, match="CUDA"):
        resolve_device("cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device() == torch.device("cuda")


def test_resume_needs_same_device(tmp_path):
    from cages.run import check_environment
    meta = dict(config="ARS", code="x", versions={}, python="3", device="cuda")
    with pytest.raises(RuntimeError, match="--device cpu"):
        check_environment({k: v for k, v in meta.items() if k != "device"}, meta)
    check_environment(meta, meta)
