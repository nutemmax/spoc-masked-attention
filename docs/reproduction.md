# Reproduce experiments and analyses

Run commands from the repository root with the environment from the README active.
The saved figures are in `overleaf/`. Raw cluster runs and sweep tables are not
included, so reproducing report figures requires those artifacts or new runs.

## Run and aggregate

```bash
python scripts/run_teacher_attention_experiment.py --config configs/examples/cpu_smoke.yaml
python scripts/aggregate_teacher_attention_sweep.py --sweep-dir results/cpu-smoke
```

Each run stores its resolved configuration, metrics, training history, learned
and teacher weights, eigenvalues, model checkpoint, and plots. Aggregation writes
`summary.csv`, `sweep_config.json`, and summary plots beside the run directories.
Use `--force` to regenerate an existing summary after adding runs.

`--n-train` sets the number of distinct samples. `--alpha` sets it to
`round(alpha * d**2)` unless `--n-train` is also supplied. `--seed` sets the master
seed. `--save-root` accepts a repository-relative or absolute output directory.
Use a separate save root for each configuration family.

## Analyze sweeps

```bash
python scripts/plot_teacher_recovery.py --root results/cpu-smoke --output-dir results/analysis/recovery
python scripts/plot_recovery_thresholds.py --root results/cpu-smoke --output-dir results/analysis/thresholds
python scripts/plot_generalization.py --root results/cpu-smoke --output-dir results/analysis/risk
python scripts/correlate_recovery_and_risk.py --root results/cpu-smoke --output-dir results/analysis/correlations
```

Use a sweep root containing several sample sizes for meaningful curves.
Analysis scripts read `summary.csv` and infer settings from `sweep_config.json`
or per-run configs. Multiple configuration families get separate output folders.
`--no-title` saves plot variants without titles.

## Run on Slurm

Set up the environment, then submit a single run:

```bash
source slurm/environment.sh
mkdir -p logs/indiv
sbatch slurm/run_experiment.sh configs/teacher_attention/default.yaml
```

Sweep submission scripts select configs from the five masking folders:

```bash
bash slurm/submit_sample_size_sweeps.sh
bash slurm/submit_regularization_sweeps.sh
```

Use `[CONFIG_DIR] [CONFIG_GLOB]` to select another config group.
Check the selection and Slurm resource directives before submitting large grids.
`sweep_linear_samples.sh`, `sweep_quadratic_samples.sh`, and
`sweep_regularization.sh` accept a config as their first argument.
Override sample sizes with `NTRAIN_CSV` and match the `sbatch --array` range.

`PROJECT_DIR`, `VENV_DIR`, and `PYTHON` override local paths.
`CLUSTER_MODULES` defaults to `gcc/13.2.0 python/3.11.7` when modules are available.
Set `CLUSTER_MODULES=''` to skip module loading. `SEED` and `SAVE_ROOT` override
the worker's seed and output root. Slurm log directories must exist at submission.

Run aggregation and all analyses without submitting jobs:

```bash
bash slurm/analyze_sweeps.sh results/cpu-smoke results/analysis
```

## Use notebooks

| Notebook | Input | Output |
| --- | --- | --- |
| `plots_presentation.ipynb` | `SPOC_SPECTRA_ROOT`: one sweep with learned eigenvalue arrays. | Sorted spectra and `eigenvalue_summary_stats.csv`. |
| `best_lambda.ipynb` | `SPOC_LAMBDA_ROOT`: one experiment family with summaries and run configs. | Aggregated rows, lambda scores, and best lambda by dimension. |

Select input paths in the parameter cells or through environment variables.
For scripts that execute every cell and save the result:

```bash
SPOC_SPECTRA_ROOT=/path/to/sweep SPOC_SPECTRA_OUTPUT="$PWD/results/spectra" \
  jupyter nbconvert --to notebook --execute --output-dir results/executed-notebooks notebooks/plots_presentation.ipynb
SPOC_LAMBDA_ROOT=/path/to/lambda-sweep SPOC_LAMBDA_OUTPUT="$PWD/results/regularization" \
  jupyter nbconvert --to notebook --execute --output-dir results/executed-notebooks notebooks/best_lambda.ipynb
```

`SPOC_SPECTRA_NTRAIN` selects the sample size for individual spectrum plots.
Use one sweep job per spectrum input and one masking/rank family per lambda
input. Repeated sample sizes or mixed settings raise an error.

## Scientific interpretation

`random` and `last` create one masking task per sample. `all` creates T separate
single-token tasks, and `k_random` creates k separate single-token tasks.
`multi_random` hides k tokens simultaneously. Sample counts refer to distinct
underlying samples; `n_train_loss_terms` records the expanded task count.

Ridge and PCA baselines reconstruct one selected token while observing every
other token. For `multi_random`, they therefore observe tokens hidden from the
attention model. Treat that comparison as unequal information, rather than a
matched benchmark. These baseline definitions are unchanged from the project.

Recovery thresholds and approximately quadratic sample scaling are empirical
observations over the tested grid. Cosine alignment does not measure recovery
of the teacher matrix's scale or prove a phase transition.

## Validate changes

```bash
python -m unittest discover -s tests -v
```

The tests use small CPU inputs and temporary outputs. They do not rerun the
full report grid or submit real Slurm jobs.
