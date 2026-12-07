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

## Scientific interpretation

The final experiments use the teacher-attention data model. Fixed-covariance
modules and their configurations belong to the earlier project stage.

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
