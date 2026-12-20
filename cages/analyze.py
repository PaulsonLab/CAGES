"""Plot best paid target observations on a common cost axis."""
from collections import Counter
import csv
import gzip
import json
from pathlib import Path

from .benchmarks import problem_for
from .run import arguments, attempts, check_config, history, location, read, read_config, protocol, MODELS
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t


def interval(array):
    a = np.asarray(array, dtype=float)
    mean = a.mean(axis=0)
    if len(a) < 2:
        return mean, np.full_like(mean, np.nan)
    return mean, t.ppf(.975, len(a)-1) * a.std(axis=0, ddof=1) / np.sqrt(len(a))


def curve(problem, rows, budget):
    # The incumbent changes only when a paid target observation improves it.
    best = -np.inf
    path = np.full(budget+1, np.nan)
    for row in rows:
        if row["level"] == 0 and row["value"] > best:
            best = row["value"]
            path[row["cumulative"]:] = problem.display(best)
    return path


def write_csv(path, rows):
    keys = dict.fromkeys(k for row in rows for k in row) or ["stage", "run", "path", "error"]
    with path.open("w", newline="", encoding="utf8") as out:
        writer = csv.DictWriter(out, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def collect(root, jobs):
    runs, selected, errors = [], {}, []
    for cfg in jobs:
        group = cfg["benchmark"], cfg["config"]
        key = (*group, cfg["seed"])
        folder = location(root, cfg)
        trials = attempts(folder)
        row = dict(**cfg, status="pending", attempts=len(trials))
        runs.append(row)
        if not trials:
            continue
        for trial in trials:
            if (trial/"failed.json").exists():
                errors.append(dict(**cfg, path=str(trial), **read(trial/"failed.json")))
            elif (trial/"stopped.json").exists():
                errors.append(dict(**cfg, path=str(trial), **read(trial/"stopped.json")))
            elif trial != trials[-1] and not (trial/"complete.json").exists():
                errors.append(dict(**cfg, path=str(trial), error="prior unfinished attempt"))
        trial = trials[-1]
        row["path"] = str(trial)
        if not (trial/"complete.json").exists():
            row["status"] = "failed" if (trial/"failed.json").exists() else "unfinished"
            if (trial/"stopped.json").exists():
                row["status"] = "stopped"
            row["partial_calls"] = len(list(trial.glob("call-*.json")))
            continue
        meta = read_config(trial)
        check_config(cfg, meta)
        result = read(trial/"complete.json")
        observed = history(trial)
        problem = problem_for(cfg)
        spent = 0
        for i, event in enumerate(observed, 1):
            level = event["level"]
            if level not in range(len(problem.costs)) or event["cost"] != problem.costs[level]:
                raise ValueError(f"Invalid source or charge in {trial}")
            spent += event["cost"]
            if event["call"] != i or event["cumulative"] != spent:
                raise ValueError(f"Broken ledger in {trial}")
        path = curve(problem, observed, cfg["budget"])
        if (spent > cfg["budget"] or spent != result["spent"] or len(observed) != result["calls"]
                or path[-1] != result["best"]):
            raise ValueError(f"Invalid completion record in {trial}")
        log = (trial/"warnings.log").read_text(errors="replace")
        row.update(result, status="completed", code=meta["code"], revision=meta["revision"],
                   protocol=protocol(meta), prior_budgets=meta.get("prior_budgets", []), optimizer=meta.get("optimizer", ""),
                   target_calls=sum(e["level"] == 0 for e in observed),
                   warnings=log.count("Warning:"),
                   random_starts=log.count("BadInitialCandidatesWarning:"),
                   optimizer_retries=log.count("Trying again with a new set of initial conditions"),
                   second_try_warnings=log.count("Optimization failed on the second try"))
        if observed[-1]["role"] == "recommendation":
            row["recommendation"] = problem.display(observed[-1]["value"])
        selected[key] = row, path
    return runs, selected, errors


def export_histories(out, runs):
    """Portable, one JSON record per completion, including the full ledger."""
    with gzip.open(out/"histories.jsonl.gz", "wt", encoding="utf8") as archive:
        for row in runs:
            if row["status"] != "completed":
                continue
            folder = Path(row["path"])
            record = dict(config=read_config(folder), calls=history(folder),
                          result=read(folder/"complete.json"),
                          warnings=row["warnings"])
            archive.write(json.dumps(record, separators=(",", ":"), allow_nan=False)+"\n")


def analyze(root, jobs, export=False):
    runs, selected, errors = collect(root, jobs)
    out = root / ("smoke-analysis" if jobs[0]["smoke"] else "analysis")
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out/"runs.csv", runs)
    write_csv(out/"failed_attempts.csv", errors)
    if export:
        export_histories(out, runs)
    summary = []
    counts = Counter(r["status"] for r in runs)
    print(dict(counts))
    lines = ["# Best paid target observations", "", ", ".join(
        f"{count} {status}" for status, count in counts.items()), "",
        "Only completed seeds enter the means. Check sample sizes before comparing methods.",
        "With two or more seeds, bands show pointwise 95% Student t intervals.", ""]
    for benchmark in dict.fromkeys(r["benchmark"] for r in runs):
        subset = [r for r in runs if r["benchmark"] == benchmark]
        budget = subset[0]["budget"]
        configs = dict.fromkeys(r["config"] for r in subset)
        fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        title = "CartPole" if benchmark == "cartpole" else "Rosenbrock"
        if jobs[0]["smoke"]:
            title += " (smoke test)"
            budget = max((r["spent"] for r in subset if "spent" in r), default=budget)
        lines.extend([f"## {title}", "", "| Configuration | Seeds | Mean best | Mean cost |",
                      "|---|---:|---:|---:|"])
        for config in configs:
            group = [r for r in subset if r["config"] == config]
            members = [(r, c) for (b, m, _), (r, c) in selected.items()
                       if (b, m) == (benchmark, config)]
            if len({(r["protocol"], tuple(r["prior_budgets"])) for r, _ in members}) > 1:
                raise ValueError(f"Incompatible {config} runs. Inspect runs.csv before pooling.")
            counts = Counter(r["status"] for r in group)
            record = dict(benchmark=benchmark, config=config, budget=subset[0]["budget"], n=len(members),
                          **{k: counts[k] for k in ("completed", "pending", "failed", "unfinished", "stopped")})
            summary.append(record)
            if not members:
                lines.append(f"| {config} | 0 | - | - |")
                continue
            for metric in ("best", "calls", "target_calls", "spent", "seconds",
                           "objective_seconds", "recommendation"):
                vals = [r[metric] for r, _ in members if metric in r]
                if vals:
                    avg, radius = interval(vals)
                    record[metric] = float(avg)
                    record[metric+"_ci95_halfwidth"] = float(radius) if len(vals)>1 else ""
            label = f"CAGES / {config}" if config in MODELS else config
            lines.append(f"| {label} | {len(members)} | {record['best']:.3f} | {record['spent']:.1f} |")
            mean, err = interval([c for _, c in members])
            if jobs[0]["smoke"]:
                end = max(r["spent"] for r, _ in members)
                mean, err = mean[:end+1], err[:end+1]
            cost = np.arange(len(mean))
            line, = ax.step(cost, mean, where="post", label=f"{label} (n={len(members)})")
            ax.plot(cost[-1], mean[-1], "o", color=line.get_color(), markersize=4, clip_on=False)
            if len(members) > 1:
                upper = mean + err
                if benchmark == "cartpole":
                    upper = np.minimum(upper, problem_for(subset[0]).display(1.))
                ax.fill_between(cost, np.maximum(0, mean-err), upper, step="post",
                                color=line.get_color(), alpha=.13)
        if ax.lines:
            if benchmark == "rosenbrock":
                if ax.dataLim.ymax > 20 * max(1., ax.dataLim.ymin):
                    ax.set_yscale("symlog", linthresh=1)
                ax.set_ylabel("Best target loss (lower is better)")
            else:
                ax.set_ylabel("Best target reward (steps, higher is better)")
            if any(r["n"] > 1 for r in summary if r["benchmark"] == benchmark):
                title += "   |   Mean and pointwise 95% t intervals"
            ax.set(xlim=(0, budget), xlabel="Cumulative evaluation cost", title=title)
            if ax.get_ylim()[0] < 0:
                ax.set_ylim(bottom=0)
            ax.grid(alpha=.2)
            ax.legend(loc="upper center", bbox_to_anchor=(.5, -.15), frameon=False,
                      ncols=2, fontsize=9)
            fig.savefig(out/f"{benchmark}.png", dpi=160)
            lines.extend(["", f"![{title} convergence]({benchmark}.png)", ""])
        plt.close(fig)
    write_csv(out/"summary.csv", summary)
    (out/"report.md").write_text("\n".join(lines)+"\n", encoding="utf8")
    print(out)


if __name__ == "__main__":
    args, jobs = arguments(analysis=True)
    analyze(args.out, jobs, args.export)
