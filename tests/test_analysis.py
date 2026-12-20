import gzip
import json
import numpy as np
import pytest
from cages.run import schedule, execute, provenance
from cages.analyze import collect, curve, export_histories, interval
from cages.benchmarks import PROBLEMS


def test_custom_seed_export_and_validation(tmp_path):
    from cages.run import location, save
    jobs = list(schedule(1, ["rosenbrock"], ["ARS"], seeds=[12, 17]))
    assert execute(tmp_path, jobs[0], provenance()) == "completed"
    runs, selected, errors = collect(tmp_path, jobs)
    assert [r["status"] for r in runs] == ["completed", "pending"]
    assert len(selected) == 1 and not errors
    export_histories(tmp_path, runs)
    with gzip.open(tmp_path/"histories.jsonl.gz", "rt") as archive:
        record, = [json.loads(line) for line in archive]
    assert record["config"]["seed"] == 12
    assert record["result"]["calls"] == len(record["calls"])
    save(location(tmp_path, jobs[0])/"attempt-0001"/"call-000001.json",
         dict(record["calls"][0], cost=0))
    with pytest.raises(ValueError, match="charge"):
        collect(tmp_path, jobs)


def test_record_optimizer_warnings(tmp_path):
    from cages.run import location
    cfg = next(schedule(1, ["rosenbrock"], ["ARS"], seeds=[10]))
    assert execute(tmp_path, cfg, provenance()) == "completed"
    log = location(tmp_path, cfg)/"attempt-0001"/"warnings.log"
    log.write_text("BadInitialCandidatesWarning: example\n"
                   "RuntimeWarning: Trying again with a new set of initial conditions.\n"
                   "RuntimeWarning: Optimization failed on the second try.\n")
    _, selected, errors = collect(tmp_path, [cfg])
    row, _ = selected["rosenbrock", "ARS", 10]
    assert not errors and row["warnings"] == 3
    assert row["random_starts"] == row["optimizer_retries"] == row["second_try_warnings"] == 1


def test_cost_axis_and_intervals():
    rows = [dict(level=0, value=-5, cumulative=10),
            dict(level=1, value=10, cumulative=11),
            dict(level=0, value=-3, cumulative=21)]
    path = curve(PROBLEMS["rosenbrock"], rows, 23)
    assert np.isnan(path[:10]).all()
    assert (path[10:21] == 5).all() and (path[21:] == 3).all()
    assert np.isnan(interval([42])[1])
    mean, ci = interval([1, 2, 3])
    assert mean == 2 and 2.48 < ci < 2.49


def test_refit_protocol_and_exclusion(tmp_path):
    from cages.run import complete, location, save
    cfg = next(schedule(1, ["cartpole"], ["MixedSingleTaskGP"]))
    path = location(tmp_path, cfg)/"attempt-0001"
    path.mkdir(parents=True)
    save(path/"config.json", dict(**cfg, code="example"))
    save(path/"complete.json", {})
    assert complete(tmp_path, cfg)
    with pytest.raises(ValueError, match="refit"):
        complete(tmp_path, dict(cfg, refit="outer"))
