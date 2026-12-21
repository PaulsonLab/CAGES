"""Run CAGES and baselines with per-evaluation checkpoints."""
import argparse
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from contextlib import redirect_stderr
from datetime import datetime, timezone
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
import traceback

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
# Deterministic cuBLAS needs a fixed workspace, set before CUDA starts.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from .benchmarks import PROBLEMS, initial_design, initialize, problem_for
from .baselines import BASELINES, IMPROVEMENT, LOGEI_OPTIMIZER, logei
from .ledger import Ledger
from .models import DEVICES, resolve_device
from .search import search, MODELS

SEEDS = {1: (10, 40, 50, 80, 90, 140, 170, 210, 220, 280), 2: tuple(range(20))}
METHODS = ("CAGES", *BASELINES, "qLogEI", "qLogNEI")
CONFIGS = (*MODELS, *BASELINES)


@lru_cache(maxsize=1)
def provenance():
    directory = Path(__file__).parent
    digest = hashlib.sha256()
    for file in sorted(directory.glob("*.py")):
        if file.name != "analyze.py":
            digest.update(file.name.encode() + file.read_text(encoding="utf8").encode())
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=directory,
                                           text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = "unavailable"
    return dict(revision=revision, code=digest.hexdigest(), platform=platform.platform(),
                python=sys.version, versions={d.name: d.version for d in metadata.distributions()},
                threads=1)


def location(root, cfg):
    folder = (Path(root) / ("smoke" if cfg["smoke"] else "runs") /
              f'stage{cfg["stage"]}' / cfg["benchmark"] / cfg["config"] /
              f'run{cfg["run"]:02d}-seed{cfg["seed"]}-budget{cfg["budget"]}')
    # Older runs stored noisy EI under the name LogEI.
    if cfg["config"] == "qLogNEI" and not folder.exists():
        legacy = folder.parent.parent / "LogEI" / folder.name
        for file in legacy.glob("attempt-*/config.json"):
            if read(file).get("acquisition") == "qLogNoisyExpectedImprovement":
                return legacy
    return folder


def schedule(stage, benchmarks=PROBLEMS, configs=CONFIGS, seeds=None, budgets=None, smoke=False,
             refit="probe", tau=.02, extend_from=None):
    for name in benchmarks:
        p = PROBLEMS[name]
        for config in configs:
            for seed in (SEEDS[stage] if seeds is None else seeds):
                index = SEEDS[stage].index(seed) if seed in SEEDS[stage] else seed+100
                job = dict(stage=stage, run=index, seed=seed, benchmark=name, config=config,
                           budget=(budgets or {}).get(name, p.budget), costs=list(p.costs),
                           smoke=smoke)
                if config in MODELS:
                    job["refit"] = refit
                if name == "cartpole":
                    job["tau"] = tau
                if extend_from is not None:
                    job["extend_from"] = extend_from
                yield job


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def protocol(meta):
    """Allow only reviewed, method-specific source equivalences across revisions."""
    manifest = read(Path(__file__).parents[1] / "configs" / "protocols.json")
    method = meta["config"]
    if method in IMPROVEMENT:
        if meta.get("optimizer") != LOGEI_OPTIMIZER:
            raise ValueError("Superseded LogEI optimizer. Use a separate output root.")
        if meta.get("acquisition") != IMPROVEMENT[method].__name__:
            raise ValueError(f"Incompatible {method} acquisition. Use a separate output root.")
    for group in manifest["equivalent"]:
        if meta["config"] in group["methods"] and meta["code"] in group["hashes"]:
            return group["hashes"][0]
    return meta["code"]


def save(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def attempts(folder):
    return sorted(folder.glob("attempt-*"))


def history(folder):
    return [read(file) for file in sorted(folder.glob("call-*.json"))]


def read_config(folder):
    meta = read(folder / "config.json")
    if meta["config"] == "LogEI" and meta.get("acquisition") == "qLogNoisyExpectedImprovement":
        meta["config"] = "qLogNEI"
    return meta


def check_config(cfg, meta):
    # Older checkpoints used the default time step and omitted the refit field.
    stored = {"tau": .02, "refit": "outer", **meta}
    for key in (*cfg, "extend_from"):
        if stored.get(key) != cfg.get(key):
            raise ValueError(f"Checkpoint {key} differs. Use a separate --out directory.")
    protocol(meta)


def complete(root, cfg):
    for a in attempts(location(root, cfg)):
        if (a / "complete.json").exists():
            check_config(cfg, read_config(a))
            return True
    return False


def checkpoint(root, cfg, previous, meta, restart):
    """Select an immutable prefix and the budget boundaries that produced it."""
    if previous and not restart:
        last = max(previous, key=lambda a: len(list(a.glob("call-*.json"))))
        rows = history(last)
        if rows:
            old = read_config(last)
            check_config(cfg, old)
            check_environment(old, meta)
            return rows, old.get("prior_budgets", [])

    if "extend_from" not in cfg:
        return [], []
    prior = dict(cfg)
    prior["budget"] = prior.pop("extend_from")
    folder = location(root, prior)
    for last in attempts(folder):
        if (last / "complete.json").exists():
            old = read_config(last)
            if "extend_from" in old:
                prior["extend_from"] = old["extend_from"]
            check_config(prior, old)
            check_environment(old, meta)
            rows = history(last)
            result = read(last / "complete.json")
            if not rows or len(rows) != result["calls"] or rows[-1]["cumulative"] != result["spent"]:
                raise ValueError(f"Incomplete ledger in {last}")
            return rows, [*old.get("prior_budgets", []), prior["budget"]]
    raise ValueError(f"Extension needs a completed run in {folder}")


def check_environment(old, meta):
    if protocol(old) != protocol(meta) or any(old[k] != meta[k] for k in ("versions", "python")):
        raise RuntimeError("Replay environment changed. Restore it or start a fresh run.")
    # Earlier checkpoints ran on the CPU. GPU arithmetic would not replay them exactly.
    device = old.get("device", "cpu")
    if device != meta["device"]:
        raise RuntimeError(f"Checkpoint ran on {device}. Pass --device {device} or --restart.")


def optimize(cfg, book, device="cpu"):
    """Run one job. "auto" uses a CUDA GPU when available and the CPU otherwise."""
    device = resolve_device(device)
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Some CUDA kernels have no deterministic variant. Log those instead of failing.
    torch.use_deterministic_algorithms(True, warn_only=device.type == "cuda")
    method = cfg["config"]
    smoke = cfg["smoke"]
    x = initialize(book, "CAGES" if method in MODELS else method, seed)
    x = x.to(device, torch.double)
    if method in MODELS:
        search(book, method, smoke, cfg["refit"], device)
    elif method in IMPROVEMENT:
        logei(book, smoke, method, device)
    elif method in ("GIBO", "ARS"):
        BASELINES[method](book, x, smoke)
    else:
        BASELINES[method](book, smoke, device)


def execute(root, cfg, source, restart=False, device="cpu"):
    folder = location(root, cfg)
    previous = attempts(folder)
    if complete(root, cfg):
        return "skipped"
    attempt = folder / f"attempt-{len(previous)+1:04d}"
    attempt.mkdir(parents=True)
    started = time.perf_counter()
    # Spawned workers can import a newer checkout than a long-running launcher.
    meta = dict(**cfg, **provenance(), launcher_revision=source["revision"], restart=restart,
                started=datetime.now(timezone.utc).isoformat(), pid=os.getpid(),
                device=str(resolve_device(device)))
    if cfg["config"] in IMPROVEMENT:
        meta.update(acquisition=IMPROVEMENT[cfg["config"]].__name__, optimizer=LOGEI_OPTIMIZER)
    try:
        replay, caps = checkpoint(root, cfg, previous, meta, restart)
        meta["prior_budgets"] = caps
        save(attempt / "config.json", meta)

        def record(row):
            row["elapsed"] = time.perf_counter() - started
            save(attempt / f'call-{row["call"]:06d}.json', row)

        book = Ledger(problem_for(cfg), cfg["budget"], record, replay, caps)
        for row in replay:
            save(attempt / f'call-{row["call"]:06d}.json', row)
        with (attempt / "warnings.log").open("w") as log, redirect_stderr(log):
            optimize(cfg, book, device)
        if len(book.rows) < len(replay):
            raise RuntimeError("Replay terminated early")
        elapsed = time.perf_counter() - started
        saved_seconds = sum(r["seconds"] for r in replay)
        save(attempt / "complete.json", dict(calls=len(book.rows), spent=book.spent,
            best=book.problem.display(book.best), replayed=len(replay), attempt_seconds=elapsed,
            seconds=elapsed+saved_seconds, objective_seconds=sum(r["seconds"] for r in book.rows)))
        return "completed"
    except Exception:
        if not (attempt / "config.json").exists():
            save(attempt / "config.json", meta)
        error = traceback.format_exc()
        save(attempt / "failed.json", dict(error=error, seconds=time.perf_counter()-started))
        return "failed " + error.splitlines()[-1]


class Parser(argparse.ArgumentParser):
    def convert_arg_line_to_args(self, line):
        return line.partition("#")[0].split()


def arguments(analysis=False):
    parser = Parser(description="Plot completed runs" if analysis else __doc__,
                    fromfile_prefix_chars="@", allow_abbrev=False,
                    epilog="Use @configs/all.args to select every method and model.")
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--benchmark", "--benchmarks", dest="benchmarks", nargs="+",
                        choices=PROBLEMS, default=["rosenbrock"])
    parser.add_argument("--method", "--methods", dest="methods", nargs="+",
                        choices=METHODS, default=["CAGES"])
    parser.add_argument("--model", "--models", dest="models", nargs="+", choices=MODELS)
    parser.add_argument("--seed", "--seeds", dest="seeds", nargs="+", type=int, default=[10])
    parser.add_argument("--budget", type=int, help="Total cost including initialization")
    parser.add_argument("--extend-from", type=int, help="Continue a completed smaller budget")
    parser.add_argument("--tau", type=float, help="CartPole target step in seconds (default .02)")
    parser.add_argument("--smoke", action="store_true", help="One reduced optimizer round")
    parser.add_argument("--refit", choices=["probe", "outer"], default="probe")
    parser.add_argument("--stage", type=int, choices=[1, 2], default=1,
                        help="Checkpoint namespace for compatibility with earlier runs")
    if analysis:
        parser.add_argument("--export", action="store_true", help="Also export histories.jsonl.gz")
    else:
        parser.add_argument("--workers", type=int, default=1)
        # The small GPs here ran faster on one CPU thread than on an A100.
        parser.add_argument("--device", choices=DEVICES, default="cpu",
                            help="cpu (default), cuda, or auto to use a CUDA GPU when available")
        parser.add_argument("--restart", action="store_true", help="Ignore incomplete attempts")
    args = parser.parse_args()
    if args.models and "CAGES" not in args.methods:
        parser.error("--model applies only to CAGES")
    if args.tau is not None and "cartpole" not in args.benchmarks:
        parser.error("--tau requires CartPole")
    if any(not 0 <= seed < 2**32 - 30 for seed in args.seeds):
        parser.error("Seeds must be between 0 and 4294967265")
    if getattr(args, "device", None) == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda needs a CUDA GPU")
    if getattr(args, "workers", 1) < 1:
        parser.error("--workers must be positive")
    if args.extend_from is not None and (args.smoke or args.extend_from < 1):
        parser.error("--extend-from needs a positive budget and a non-smoke run")
    models = args.models or [MODELS[0]]
    configs = dict.fromkeys(c for m in args.methods for c in (models if m == "CAGES" else [m]))
    budgets = {b: args.budget for b in PROBLEMS} if args.budget is not None else {}
    jobs = list(schedule(args.stage, dict.fromkeys(args.benchmarks), configs,
                         dict.fromkeys(args.seeds), budgets, args.smoke, args.refit,
                         .02 if args.tau is None else args.tau, args.extend_from))
    for cfg in jobs:
        try:
            p = problem_for(cfg)
        except ValueError as exc:
            parser.error(str(exc))
        if args.extend_from is not None and args.extend_from >= cfg["budget"]:
            parser.error("--extend-from must be smaller than the new budget")
        method = "CAGES" if cfg["config"] in MODELS else cfg["config"]
        design = initial_design(p, method, cfg["seed"])
        minimum = sum(p.costs[k] for _, k in design)
        if cfg["budget"] < minimum:
            parser.error(f"{p.name} {cfg['config']} needs at least {minimum} for initialization")
    return args, jobs


def main():
    args, jobs = arguments()
    source = provenance()
    try:
        pending = [cfg for cfg in jobs if not complete(args.out, cfg)]
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print(f"{len(pending)} pending, {len(jobs)-len(pending)} already complete", flush=True)
    failed = 0
    if args.workers == 1:
        for cfg in pending:
            status = execute(args.out, cfg, source, args.restart, args.device)
            print(location(args.out, cfg), status, flush=True)
            failed += status.startswith("failed")
    elif pending:
        # CUDA cannot be used in forked workers.
        with ProcessPoolExecutor(max_workers=min(args.workers, len(pending)),
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = {pool.submit(execute, args.out, c, source, args.restart, args.device): c
                       for c in pending}
            for f in as_completed(futures):
                status = f.result()
                print(location(args.out, futures[f]), status, flush=True)
                failed += status.startswith("failed")
    if failed:
        raise SystemExit(f"{failed} failures. Inspect failed.json and rerun to retry.")


if __name__ == "__main__":
    main()
