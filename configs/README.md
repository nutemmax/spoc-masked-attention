# Configurations

YAML settings for masked teacher-attention experiments.
Start with `examples/cpu_smoke.yaml` for a small CPU run.

```text
configs/
├── examples/cpu_smoke.yaml
└── teacher_attention/
    ├── default.yaml
    ├── random/
    ├── last/
    ├── all/
    ├── k_random/
    └── multi_random/
```

Example: `random_d50_r20_rstar20_scaled_lambda0p05.yaml`

- `d50`, `r20`, `rstar20`: dimension, student rank, teacher rank.
- `scaled`: scaled Gaussian teacher initialization.
- `lambda0p05`: regularization 0.05. Decimal points use `p`.
- `k_random2`: two separate single-token views.
- `multi_random2`: two tokens masked together.
- Extra suffixes record settings that differ from the defaults.

The YAML defines all settings.
