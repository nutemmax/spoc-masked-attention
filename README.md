# Teacher recovery in a masked attention model

Code for Emma Anastassova's Spring 2026 semester project at EPFL's
[Statistical Physics of Computation Laboratory](https://www.epfl.ch/labs/spoc/),
supervised by Vittorio Erba, Fabrizio Boncoraglio, and Prof. Lenka Zdeborová.

The project studies masked token reconstruction with tied single-head attention
in a synthetic teacher–student model. Experiments compare five masking schemes
and measure teacher recovery, generalization, and sample complexity as dimension
and teacher rank vary. See the [project report](docs/report.pdf).

## Run locally

Use Python 3.11 or later. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/run_teacher_attention_experiment.py --config configs/examples/cpu_smoke.yaml
```

The small CPU example saves metrics, training history, weights, and plots under
`results/cpu-smoke/`. It checks the workflow; it does not reproduce the report's
full experiments.

## Repository structure

| Directory | Contents |
| --- | --- |
| `src/` | Data generators, attention model, training, baselines, and metrics. |
| `configs/` | Experiment settings and a small CPU example. |
| `scripts/` | Experiment, aggregation, and plotting entrypoints. |
| `slurm/` | Cluster environment setup, jobs, and sweep submission. |
| `notebooks/` | Spectral, regularization, and earlier covariance analyses. |
| `overleaf/` | Saved report and presentation figures. |
| `docs/` | Final report and reproduction instructions. |
| `tests/` | CPU workflow and regression checks. |

Generated runs belong in `results/` and are ignored by Git. Full cluster run
artifacts are not included. See [reproduction](docs/reproduction.md) for sweeps,
analysis commands, notebook inputs, and interpretation limits.

## Inspiration

- Boncoraglio et al., [Single-Head Attention in High Dimensions: A Theory of Generalization, Weights Spectra, and Scaling Laws](https://arxiv.org/abs/2509.24914).
- Wortsman et al., [A Random Matrix Theory of Masked Self-Supervised Regression](https://arxiv.org/abs/2601.23208).
