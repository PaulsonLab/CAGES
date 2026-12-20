# CAGES

**Cost-Aware Gradient Entropy Search for Efficient Local Multi-Fidelity Bayesian Optimization**

[Wei-Ting Tang and Joel A. Paulson](https://arxiv.org/abs/2405.07760) · IEEE Conference on Decision and Control (CDC), 2024

[Paper](https://doi.org/10.1109/CDC56724.2024.10886516) · [Open PDF](https://arxiv.org/pdf/2405.07760v2) · [Implementation details](docs/methods.md)

CAGES learns a local search direction from expensive target evaluations and cheaper approximations. At each probe it chooses a point and an information source to maximize the expected reduction in entropy of the **target gradient per unit cost**. It then takes a projected step along the posterior mean gradient and evaluates the target.

<img src="figure/Rosenbrock_parity_new.png" width="390" alt="Predicted versus true negative Rosenbrock values for the mixed GP">

*An example from the original repository shows mixed-GP predictions against true values on 12D Rosenbrock. The dashed line indicates perfect agreement.*

## Installation

Use Python 3.12 from the repository root. [requirements.txt](requirements.txt) pins the tested environment, including PyTorch 2.10, BoTorch 0.17, GPyTorch 1.15.2 and Gymnasium 1.2.3. Runs use double precision on CPU.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

In PowerShell, activate with `.\.venv\Scripts\Activate.ps1` in place of `source`.

## Quick start

Run one reduced CAGES iteration on Rosenbrock and plot the logged evaluations.

```sh
python -m cages.run --smoke
python -m cages.analyze --smoke
```

The defaults are `CAGES`, `MixedSingleTaskGP`, seed 10 and GP refitting after every probe. Smoke runs use the real initial design and simulators with less acquisition optimization. For a check of all 16 method–benchmark pairs, run

```sh
python -m cages.run @configs/all.args --smoke --workers 3
python -m cages.analyze @configs/all.args --smoke --export
```

## Experiments

| `--method` | Surrogate or search rule |
|---|---|
| `CAGES` | Choose `--model MixedSingleTaskGP`, `MultiTaskGP`, `LVGP` or `LMGP` |
| `MFBO` | Discrete multi-fidelity knowledge gradient with a terminal target recommendation |
| `GIBO` | Local reduction in gradient covariance trace |
| `LogEI` | Analytic log expected improvement on the target |
| `ARS` | Augmented random search with mirrored perturbations |

Additional target-only variants are `qLogEI` and `qLogNEI` (noisy improvement). Older checkpoints labeled `LogEI` that used noisy improvement are read with `--method qLogNEI`.

| `--benchmark` | Domain | Costs, target first | Default budget | Initial cost for CAGES or MFBO / GIBO or LogEI / ARS |
|---|---|---|---:|---|
| `rosenbrock` | [0, 2]¹² | 10, 1 | 400 | 55 / 50 / 10 |
| `cartpole` | [−1, 1]¹⁰ | 10, 2, 1 | 300 | 130 / 130 / 10 |

Budgets include initialization and all evaluations. A method may leave a balance if it cannot afford another update. Use space-separated lists for benchmarks, methods, CAGES models and seeds. Flags after an `@configs/…` file override its entries.

```sh
python -m cages.run --benchmark rosenbrock --model LVGP --seed 10 --budget 70
python -m cages.run --benchmark cartpole --method ARS --seed 2 3 --budget 60 --out outputs/ars
python -m cages.analyze --benchmark cartpole --method ARS --seed 2 3 --budget 60 --out outputs/ars
```

CartPole sets `tau` on each local environment instance. Gymnasium needs no edits. The three sources average 100, 40 and 10 resets at time steps of 0.02, 0.04 and 0.02 seconds. A custom `--tau` changes these to τ, 2τ and τ, with horizons rounded to ten simulated seconds. The nominal costs stay fixed.

```sh
python -m cages.run --benchmark cartpole --model MultiTaskGP --seed 10 --budget 145 --tau 0.025 --out outputs/custom
```

### Reproduce the paper setup

[configs/paper.args](configs/paper.args) uses the LVGP prior and outer-loop hyperparameter fitting of Algorithm 1. It runs both Section IV problems with all four baselines and ten paired seeds. MFBO uses 128 fantasies and can take substantial CPU time. For a short pilot, append `--seed 10 --smoke` to both commands.

```sh
python -m cages.run @configs/paper.args --out outputs/paper --workers 3
python -m cages.analyze @configs/paper.args --out outputs/paper --export
```

This reproduces the benchmark definitions and algorithm settings where specified. Exact published curves are not guaranteed. The [protocol](docs/methods.md) specifies the seed list, fixed initial allocations, raw CartPole states and budget handling. The plots use the best paid target observation for every method, with 95% t intervals. The paper shows one standard error and evaluates MFBO recommendations along the trajectory. Per-probe refitting and the three other CAGES models are additional experiments.

### Checkpoints and plots

Repeat an interrupted command to resume. Each attempt under `outputs/runs/` saves `config.json`, atomic `call-*.json` records, warnings and a completion or failure record. Replay reconstructs optimizer decisions and checks the saved inputs, source and cost before reusing evaluations. Completed jobs are skipped. Use `--restart` to retry an incomplete attempt from scratch and a separate `--out` for changed settings or dependencies.

To continue the completed Rosenbrock example above, specify its original cap and the new total. Earlier batches and recommendations remain charged, so an extension can follow a different trajectory from a fresh run at the larger budget.

```sh
python -m cages.run --benchmark rosenbrock --model LVGP --seed 10 --extend-from 70 --budget 90
python -m cages.analyze --benchmark rosenbrock --model LVGP --seed 10 --extend-from 70 --budget 90
```

Pass the same selection flags and output root to `cages.analyze`. Each analysis refreshes `analysis/report.md`, CSV summaries and convergence plots under that root. `--export` adds compressed JSON histories. Smoke outputs use `smoke/` and `smoke-analysis/`. Only completed seeds contribute to mean target loss (lower is better) or mean CartPole steps (higher is better).

## Repository layout

- [cages/](cages/) contains the GP models, gradient calculations, CAGES search, baselines, benchmarks, evaluation ledger, runner and analysis.
- [configs/](configs/) contains experiment arguments and checkpoint compatibility metadata.
- [tests/](tests/) covers posterior derivatives, acquisitions, simulators, cost accounting and recovery.

## Acknowledgments

Built on [BoTorch](https://botorch.org/) and [Gymnasium](https://gymnasium.farama.org/). The baselines adapt [BoTorch's MF-KG tutorial](https://botorch.org/docs/v0.17.0/tutorials/discrete_multi_fidelity_bo), [Müller et al.'s GIBO and ARS implementation](https://github.com/sarmueller/gibo) and [BO-Arena](https://github.com/bo-arena/bo-arena). See [implementation notes and licenses](docs/methods.md) for details and references for [LVGP](https://arxiv.org/abs/1806.07504) and [LMGP](https://arxiv.org/abs/2102.03935).

## Citation

```bibtex
@inproceedings{tang2024cages,
  author    = {Wei-Ting Tang and Joel A. Paulson},
  title     = {{CAGES}: Cost-Aware Gradient Entropy Search for Efficient Local Multi-Fidelity Bayesian Optimization},
  booktitle = {2024 IEEE 63rd Conference on Decision and Control (CDC)},
  pages     = {1547--1552},
  year      = {2024},
  doi       = {10.1109/CDC56724.2024.10886516}
}
```
