from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baselines.pca import evaluate_pca, fit_pca
from src.baselines.ridge import evaluate_ridge, fit_ridge_per_feature
from src.data.generator_teacher_attention import (
    generate_single_mask_teacher_attention_dataset_torch,
    generate_teacher_weights_torch,
)
from src.evaluation.metrics import (
    attention_level_error_torch,
    compute_effective_rank,
    compute_eigenvalues_symmetric,
    compute_spectral_concentration,
    compute_trace,
    compute_weights_norm,
    matrix_cosine_similarity_torch,
    relative_frobenius_error_torch,
    teacher_recovery_metrics_torch,
    centered_matrix_cosine_similarity_torch,
)
from src.models.attention import TiedSingleHeadAttention
from src.training.trainer import evaluate_reconstruction_loss, fit
from src.utils.config import apply_overrides, get_torch_dtype, load_config, validate_config
from src.utils.io import create_run_dir, format_float_for_name, save_json
from src.utils.wandb import (
    finish_wandb,
    init_wandb_if_enabled,
    log_final_metrics,
    log_training_history,
)
import src.utils.plots as plots


def set_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_run_seed(master_seed: int, n_train: int, alpha: float | None = None) -> int:
    """
    Deterministically derive a run-specific seed from a master seed and n_train.

    This ensures that different n_train values use different randomness, while the
    whole sweep remains reproducible from the master seed.
    """
    seed_sequence = np.random.SeedSequence([
        int(master_seed),
        int(n_train),
        0 if alpha is None else int(round(float(alpha) * 1_000_000)),
    ])

    return int(seed_sequence.generate_state(1, dtype=np.uint32)[0])


def resolve_r_star(value, d: int) -> int:
    if value is None:
        return d
    if isinstance(value, str) and value.lower() == "d":
        return d

    r_star = int(value)
    if r_star <= 0:
        raise ValueError("r_star must be positive.")
    return r_star


def safe_relative_improvement(baseline_risk: float, model_risk: float) -> float:
    if np.isclose(baseline_risk, 0.0):
        return float("nan")
    return float((baseline_risk - model_risk) / baseline_risk)


def build_teacher_attention_suffix(config: dict, actual_n_train: int) -> str:
    data_cfg = config["data"]
    model_cfg = config["model"]
    teacher_cfg = config["teacher"]
    training_cfg = config["training"]
    experiment_cfg = config["experiment"]

    r_star_label = teacher_cfg.get("r_star")
    if r_star_label is None:
        r_star_label = "d"

    run_seed = int(experiment_cfg.get("run_seed", experiment_cfg.get("seed", 0)))

    parts = [
        "teacher_attention",
        f"init_{teacher_cfg['init']}",
        f"rstar_{r_star_label}",
        f"bstar_{format_float_for_name(float(teacher_cfg['beta_star']))}",
        f"sigstar_{format_float_for_name(float(teacher_cfg['sigma_star']))}",
        f"mask_{data_cfg['masking_strategy']}",
        f"k_{int(data_cfg.get('masks_per_sample', 1))}",
        f"d_{int(data_cfg['d'])}",
        f"T_{int(data_cfg['T'])}",
        f"r_{int(model_cfg['r'])}",
        f"beta_{format_float_for_name(float(model_cfg['beta']))}",
        f"lambda_{training_cfg['lambda_reg']}",
        f"lr_{training_cfg['learning_rate']}",
        f"iter_{int(training_cfg['n_steps'])}",
        f"ntrain_{int(actual_n_train)}",
        f"runseed_{run_seed}",
    ]

    return "__".join(parts).replace(".", "p")


def compute_spectral_metrics_from_matrix(matrix: np.ndarray, prefix: str) -> tuple[dict, np.ndarray]:
    eigenvalues = compute_eigenvalues_symmetric(matrix)

    trace = compute_trace(matrix)
    top_eigenvalue = float(eigenvalues[0])
    min_eigenvalue = float(eigenvalues[-1])
    R1 = compute_spectral_concentration(eigenvalues)
    effective_rank = compute_effective_rank(eigenvalues)
    frobenius_norm = float(np.linalg.norm(matrix, ord="fro"))

    metrics = {
        f"{prefix}_trace": float(trace),
        f"{prefix}_top_eigenvalue": top_eigenvalue,
        f"{prefix}_min_eigenvalue": min_eigenvalue,
        f"{prefix}_R1": float(R1),
        f"{prefix}_effective_rank": float(effective_rank),
        f"{prefix}_frobenius_norm": frobenius_norm,
    }

    return metrics, eigenvalues


def compute_history_summaries(history: dict[str, list[float]]) -> dict[str, float]:
    objective_history = history.get("objective", [])
    train_loss_history = history.get("train_loss", [])

    initial_objective = float(objective_history[0]) if objective_history else float("nan")
    final_objective = float(objective_history[-1]) if objective_history else float("nan")
    best_objective = float(min(objective_history)) if objective_history else float("nan")
    objective_reduction = initial_objective - final_objective if objective_history else float("nan")

    initial_train_loss_history = float(train_loss_history[0]) if train_loss_history else float("nan")
    final_train_loss_history = float(train_loss_history[-1]) if train_loss_history else float("nan")
    best_train_loss_history = float(min(train_loss_history)) if train_loss_history else float("nan")
    train_loss_reduction = (
        initial_train_loss_history - final_train_loss_history
        if train_loss_history else float("nan")
    )

    return {
        "initial_objective": initial_objective,
        "final_objective": final_objective,
        "best_objective": best_objective,
        "objective_reduction": objective_reduction,
        "initial_train_loss_history": initial_train_loss_history,
        "final_train_loss_history": final_train_loss_history,
        "best_train_loss_history": best_train_loss_history,
        "train_loss_reduction": train_loss_reduction,
    }


def generate_random_student_matrix_like_model(
    model: TiedSingleHeadAttention,
    random_baseline_seed: int,
) -> torch.Tensor:
    """Generate a random untrained student matrix S_rand with the same initialization law as the model."""
    d_model, r_model = model.W.shape

    generator = torch.Generator(device=model.W.device)
    generator.manual_seed(int(random_baseline_seed))

    W_rand = torch.randn(
        d_model,
        r_model,
        dtype=model.W.dtype,
        device=model.W.device,
        generator=generator,
    ) / np.sqrt(r_model)

    return (W_rand @ W_rand.T) / np.sqrt(d_model * r_model)


def compute_random_baseline_metrics(
    model: TiedSingleHeadAttention,
    S_star_t: torch.Tensor,
    random_baseline_seed: int,
    n_random_baselines: int,
) -> dict[str, float]:
    """Compute random-student baseline cosine metrics averaged over multiple random students."""
    if n_random_baselines <= 0:
        raise ValueError("n_random_baselines must be positive.")

    raw_cosines = []
    centered_cosines = []

    for i in range(n_random_baselines):
        S_rand_t = generate_random_student_matrix_like_model(
            model=model,
            random_baseline_seed=int(random_baseline_seed) + i,
        )

        raw_cosines.append(matrix_cosine_similarity_torch(S_rand_t, S_star_t))
        centered_cosines.append(centered_matrix_cosine_similarity_torch(S_rand_t, S_star_t))

    raw_cosines_np = np.asarray(raw_cosines, dtype=float)
    centered_cosines_np = np.asarray(centered_cosines, dtype=float)

    d = S_star_t.shape[0]
    baseline_sqrt_d = np.sqrt(d)

    return {
        "random_baseline_cosine_S_S_star": float(np.mean(raw_cosines_np)),
        "random_baseline_centered_cosine_S_S_star": float(np.mean(centered_cosines_np)),
        "random_baseline_cosine_S_S_star_mean": float(np.mean(raw_cosines_np)),
        "random_baseline_cosine_S_S_star_std": float(np.std(raw_cosines_np)),
        "random_baseline_centered_cosine_S_S_star_mean": float(np.mean(centered_cosines_np)),
        "random_baseline_centered_cosine_S_S_star_std": float(np.std(centered_cosines_np)),
        "n_random_baselines": int(n_random_baselines),
        "baseline_sqrt_d": float(baseline_sqrt_d),
    }


def compute_run_metrics(
    model: TiedSingleHeadAttention,
    W_star_t: torch.Tensor,
    S_star_t: torch.Tensor,
    train_loss: float,
    population_risk: float,
    ridge_train_loss: float,
    ridge_population_risk: float,
    pca_train_loss: float,
    pca_population_risk: float,
    pca_n_components: int,
    history: dict[str, list[float]],
    runtime_seconds: float,
    n_steps: int,
    master_seed: int,
    run_seed: int,
    random_baseline_seed: int,
    random_baseline_metrics: dict[str, float],
    n_train: int,
    n_population: int,
    n_train_loss_terms: int,
    n_population_loss_terms: int,
    alpha: float | None,
    config_suffix: str,
):
    W = model.W.detach().cpu().numpy()
    S = model.attention_matrix().detach().cpu().numpy()
    W_star = W_star_t.detach().cpu().numpy()
    S_star = S_star_t.detach().cpu().numpy()

    S_metrics, eigenvalues = compute_spectral_metrics_from_matrix(S, prefix="S")
    S_star_metrics, eigenvalues_star = compute_spectral_metrics_from_matrix(S_star, prefix="S_star")

    with torch.no_grad():
        S_t = model.attention_matrix()

        teacher_metrics = {
            "cosine_S_S_star": matrix_cosine_similarity_torch(S_t, S_star_t),
            "centered_cosine_S_S_star": centered_matrix_cosine_similarity_torch(S_t, S_star_t),
            "relative_error_S_S_star": relative_frobenius_error_torch(S_t, S_star_t),
        }

        teacher_metrics.update(random_baseline_metrics)

    metrics = {
        "alpha": float(alpha) if alpha is not None else None,
        "master_seed": int(master_seed),
        "run_seed": int(run_seed),
        "seed": int(run_seed),  # backward compatibility: seed now means run seed
        "teacher_seed": int(master_seed),
        "train_data_seed": int(run_seed + 1),
        "population_data_seed": int(master_seed + 10_000_000),
        "student_init_seed": int(master_seed + 20_000_000),
        "random_baseline_seed": int(random_baseline_seed),
        "n_random_baselines": int(random_baseline_metrics.get("n_random_baselines", 1)),
        "n_train": int(n_train),
        "n_population": int(n_population),
        "n_train_loss_terms": int(n_train_loss_terms),
        "n_population_loss_terms": int(n_population_loss_terms),
        "train_loss": float(train_loss),
        "population_risk": float(population_risk),
        "generalization_gap": float(population_risk - train_loss),
        "runtime_seconds": float(runtime_seconds),
        "runtime_per_step_seconds": float(runtime_seconds / n_steps) if n_steps > 0 else float("nan"),
        "weight_norm": float(compute_weights_norm(W)),
        "W_star_norm": float(compute_weights_norm(W_star)),
        "ridge_lambda": 1e-2,
        "ridge_train_loss": float(ridge_train_loss),
        "ridge_population_risk": float(ridge_population_risk),
        "ridge_generalization_gap": float(ridge_population_risk - ridge_train_loss),
        "attention_vs_ridge_gap": float(population_risk - ridge_population_risk),
        "attention_vs_ridge_relative_improvement": safe_relative_improvement(
            ridge_population_risk,
            population_risk,
        ),
        "pca_n_components": int(pca_n_components),
        "pca_train_loss": float(pca_train_loss),
        "pca_population_risk": float(pca_population_risk),
        "pca_generalization_gap": float(pca_population_risk - pca_train_loss),
        "attention_vs_pca_gap": float(population_risk - pca_population_risk),
        "attention_vs_pca_relative_improvement": safe_relative_improvement(
            pca_population_risk,
            population_risk,
        ),
        "config_suffix": config_suffix,
    }

    metrics.update(compute_history_summaries(history))
    metrics.update(S_metrics)
    metrics.update(S_star_metrics)
    metrics.update(teacher_metrics)

    return metrics, W, S, W_star, S_star, eigenvalues, eigenvalues_star


def run_experiment(config: dict) -> dict:
    experiment_cfg = config.setdefault("experiment", {})
    master_seed = int(experiment_cfg.get("master_seed", experiment_cfg.get("seed", 0)))

    T = int(config["data"]["T"])
    d = int(config["data"]["d"])
    r = int(config["model"]["r"])
    alpha = config["training"].get("alpha")
    n_train_override = config["training"].get("n_train")
    mask_value = float(config["data"]["mask_value"])
    masking_strategy = str(config["data"]["masking_strategy"])
    masks_per_sample = int(config["data"].get("masks_per_sample", 1))

    allowed_masking_strategies = {"random", "last", "all", "k_random", "multi_random"}
    if masking_strategy not in allowed_masking_strategies:
        raise ValueError(
            "Unknown masking_strategy. Use one of: 'random', 'last', 'all', 'k_random', 'multi_random'."
        )

    if masking_strategy not in {"k_random", "multi_random"} and masks_per_sample != 1:
        raise ValueError(
            "masks_per_sample should be 1 unless masking_strategy is 'k_random' or 'multi_random'."
        )

    if masking_strategy in {"k_random", "multi_random"} and not (1 <= masks_per_sample <= T):
        raise ValueError(
            "For k_random or multi_random, masks_per_sample must satisfy 1 <= masks_per_sample <= T."
        )

    # allow r != d, but require a valid positive rank.
    if r <= 0:
        raise ValueError(f"model.r must be positive, got r={r}.")

    if r > d:
        raise ValueError(
            f"model.r={r} is larger than d={d}. "
            "This is not supported for low-rank teacher/student experiments."
        )

    if n_train_override is not None:
        n_train_override = int(n_train_override)
        if n_train_override <= 0:
            raise ValueError("n_train must be positive.")
    else:
        if alpha is None:
            raise ValueError("Either training.n_train or training.alpha must be provided.")
        alpha = float(alpha)

    if n_train_override is not None:
        actual_n_train = n_train_override
    else:
        actual_n_train = int(round(float(alpha) * (d ** 2)))

    run_seed = make_run_seed(
        master_seed=master_seed,
        n_train=actual_n_train,
        alpha=float(alpha) if n_train_override is None else None,
    )

    teacher_seed = int(master_seed)
    train_data_seed = int(run_seed + 1)
    population_data_seed = int(master_seed + 10_000_000)
    student_init_seed = int(master_seed + 20_000_000)
    random_baseline_seed = int(master_seed + 30_000_000)

    config["experiment"]["master_seed"] = int(master_seed)
    config["experiment"]["run_seed"] = int(run_seed)
    config["experiment"]["seed"] = int(run_seed)

    config["experiment"]["teacher_seed"] = int(teacher_seed)
    config["experiment"]["train_data_seed"] = int(train_data_seed)
    config["experiment"]["population_data_seed"] = int(population_data_seed)
    config["experiment"]["student_init_seed"] = int(student_init_seed)
    config["experiment"]["random_baseline_seed"] = int(random_baseline_seed)

    set_seeds(run_seed)

    dtype = get_torch_dtype(config["model"]["dtype"])
    device = config["model"]["device"]
    normalize_sqrt_d = bool(config["model"]["normalize_sqrt_d"])

    teacher_cfg = config["teacher"]
    r_star = resolve_r_star(teacher_cfg.get("r_star"), d)

    # allow r_star != d, but require valid teacher rank
    if r_star <= 0:
        raise ValueError(f"teacher.r_star must be positive, got r_star={r_star}.")

    if r_star > d:
        raise ValueError(
            f"teacher.r_star={r_star} is larger than d={d}. "
            "Please use r_star <= d."
        )

    beta_star = float(teacher_cfg["beta_star"])
    teacher_init = str(teacher_cfg["init"])
    sigma_star = float(teacher_cfg["sigma_star"])

    torch.manual_seed(teacher_seed)
    W_star_t, S_star_t = generate_teacher_weights_torch(
        d=d,
        r_star=r_star,
        teacher_init=teacher_init,
        sigma_star=sigma_star,
        dtype=dtype,
        device=device,
    )

    torch.manual_seed(train_data_seed)
    train_data = generate_single_mask_teacher_attention_dataset_torch(
        n_samples=actual_n_train,
        T=T,
        d=d,
        S_star=S_star_t,
        beta_star=beta_star,
        mask_value=mask_value,
        dtype=dtype,
        device=device,
        masking_strategy=masking_strategy,
        masks_per_sample=masks_per_sample,
        normalize_sqrt_d=normalize_sqrt_d,
    )

    n_population = int(config["evaluation"]["n_population"])

    torch.manual_seed(population_data_seed)
    pop_data = generate_single_mask_teacher_attention_dataset_torch(
        n_samples=n_population,
        T=T,
        d=d,
        S_star=S_star_t,
        beta_star=beta_star,
        mask_value=mask_value,
        dtype=dtype,
        device=device,
        masking_strategy=masking_strategy,
        masks_per_sample=masks_per_sample,
        normalize_sqrt_d=normalize_sqrt_d,
    )

    X_train_t = train_data["X"]
    X_tilde_train_t = train_data["X_tilde"]
    mask_train_t = train_data["mask_indices"]
    n_train_loss_terms = int(X_train_t.shape[0])

    X_pop_t = pop_data["X"]
    X_tilde_pop_t = pop_data["X_tilde"]
    mask_pop_t = pop_data["mask_indices"]
    n_population_loss_terms = int(X_pop_t.shape[0])

    torch.manual_seed(student_init_seed)
    model = TiedSingleHeadAttention(
        d=d,
        r=r,
        beta=float(config["model"]["beta"]),
        normalize_sqrt_d=normalize_sqrt_d,
        dtype=dtype,
        device=device,
    )

    eval_every = int(config["evaluation"].get("eval_every", 25))
    track_attention_error = bool(
        config["evaluation"].get("track_attention_error_during_training", True)
    )
    n_random_baselines = int(config["evaluation"].get("n_random_baselines", 10))

    random_baseline_metrics = compute_random_baseline_metrics(
        model=model,
        S_star_t=S_star_t,
        random_baseline_seed=random_baseline_seed,
        n_random_baselines=n_random_baselines,
    )

    wandb_module = init_wandb_if_enabled(
        config=config,
        actual_n_train=actual_n_train,
        alpha=float(alpha) if n_train_override is None else None,
        seed=run_seed,
    )

    subset_size = int(config["evaluation"].get("attention_metric_subset_size", 512))
    subset_size = min(subset_size, n_population_loss_terms)

    X_tilde_metric_t = X_tilde_pop_t[:subset_size]
    A_star_metric_t = pop_data["A_star"][:subset_size]

    def extra_eval_fn(current_model) -> dict[str, float]:
        metrics = teacher_recovery_metrics_torch(
            model=current_model,
            S_star=S_star_t,
            X_tilde=X_tilde_metric_t if track_attention_error else None,
            A_star=A_star_metric_t if track_attention_error else None,
        )

        S_current_t = current_model.attention_matrix()

        metrics["centered_cosine_S_S_star"] = centered_matrix_cosine_similarity_torch(
            S_current_t,
            S_star_t,
        )

        metrics["random_baseline_cosine_S_S_star"] = random_baseline_metrics[
            "random_baseline_cosine_S_S_star_mean"
        ]

        metrics["random_baseline_centered_cosine_S_S_star"] = random_baseline_metrics[
            "random_baseline_centered_cosine_S_S_star_mean"
        ]

        metrics["random_baseline_cosine_S_S_star_mean"] = random_baseline_metrics[
            "random_baseline_cosine_S_S_star_mean"
        ]

        metrics["random_baseline_cosine_S_S_star_std"] = random_baseline_metrics[
            "random_baseline_cosine_S_S_star_std"
        ]

        metrics["random_baseline_centered_cosine_S_S_star_mean"] = random_baseline_metrics[
            "random_baseline_centered_cosine_S_S_star_mean"
        ]

        metrics["random_baseline_centered_cosine_S_S_star_std"] = random_baseline_metrics[
            "random_baseline_centered_cosine_S_S_star_std"
        ]

        return metrics

    n_steps = int(config["training"]["n_steps"])
    start_time = time.perf_counter()

    try:
        history = fit(
            model=model,
            X_tilde=X_tilde_train_t,
            X=X_train_t,
            mask_indices=mask_train_t,
            n_steps=n_steps,
            learning_rate=float(config["training"]["learning_rate"]),
            lambda_reg=float(config["training"]["lambda_reg"]),
            X_tilde_eval=X_tilde_pop_t,
            X_eval=X_pop_t,
            mask_eval=mask_pop_t,
            eval_every=eval_every,
            extra_eval_fn=extra_eval_fn,
        )
        runtime_seconds = time.perf_counter() - start_time

        train_loss = evaluate_reconstruction_loss(
            model,
            X_tilde_train_t,
            X_train_t,
            mask_train_t,
        )
        population_risk = evaluate_reconstruction_loss(
            model,
            X_tilde_pop_t,
            X_pop_t,
            mask_pop_t,
        )

        X_train_np = X_train_t.detach().cpu().numpy()
        mask_train_np = mask_train_t.detach().cpu().numpy()
        X_pop_np = X_pop_t.detach().cpu().numpy()
        mask_pop_np = mask_pop_t.detach().cpu().numpy()

        ridge_lambda = 1e-2
        ridge_weights = fit_ridge_per_feature(X_train_np, lambda_reg=ridge_lambda)
        ridge_train_loss = evaluate_ridge(
            X=X_train_np,
            mask_indices=mask_train_np,
            weights_by_token=ridge_weights,
        )
        ridge_population_risk = evaluate_ridge(
            X=X_pop_np,
            mask_indices=mask_pop_np,
            weights_by_token=ridge_weights,
        )

        Td = T * d
        pca_n_components_cfg = config["evaluation"].get("pca_n_components")
        if pca_n_components_cfg is None:
            pca_n_components = min(75, Td // 2)
        else:
            pca_n_components = int(pca_n_components_cfg)
        
        # no more than available samples
        pca_n_components = min(
            pca_n_components,
            X_train_np.shape[0],
            Td,
        )

        pca_model = fit_pca(X_train_np, n_components=pca_n_components)
        pca_n_components = int(pca_model["n_components"])
        pca_train_loss = evaluate_pca(
            X=X_train_np,
            mask_indices=mask_train_np,
            pca_model=pca_model,
        )
        pca_population_risk = evaluate_pca(
            X=X_pop_np,
            mask_indices=mask_pop_np,
            pca_model=pca_model,
        )

        config_suffix = build_teacher_attention_suffix(config, actual_n_train=actual_n_train)

        metrics, W, S, W_star, S_star, eigenvalues, eigenvalues_star = compute_run_metrics(
            model=model,
            W_star_t=W_star_t,
            S_star_t=S_star_t,
            train_loss=train_loss,
            population_risk=population_risk,
            ridge_train_loss=ridge_train_loss,
            ridge_population_risk=ridge_population_risk,
            pca_train_loss=pca_train_loss,
            pca_population_risk=pca_population_risk,
            pca_n_components=pca_n_components,
            history=history,
            runtime_seconds=runtime_seconds,
            n_steps=n_steps,
            master_seed=master_seed,
            run_seed=run_seed,
            random_baseline_seed=random_baseline_seed,
            random_baseline_metrics=random_baseline_metrics,
            n_train=actual_n_train,
            n_population=n_population,
            n_train_loss_terms=n_train_loss_terms,
            n_population_loss_terms=n_population_loss_terms,
            alpha=float(alpha) if n_train_override is None else None,
            config_suffix=config_suffix,
        )

        metrics["teacher_init"] = teacher_init
        metrics["r"] = int(r)
        metrics["r_star"] = int(r_star)
        metrics["kappa"] = float(r / d)
        metrics["kappa_star"] = float(r_star / d)
        metrics["beta_star"] = float(beta_star)
        metrics["sigma_star"] = float(sigma_star)

        if track_attention_error:
            metrics["final_attention_level_error"] = attention_level_error_torch(
                model=model,
                X_tilde=X_tilde_metric_t,
                A_star=A_star_metric_t,
                normalize_by_T2=True,
            )

        log_training_history(
            wandb_module=wandb_module,
            history=history,
            eval_every=eval_every,
        )

        log_final_metrics(
            wandb_module=wandb_module,
            metrics=metrics,
            step=n_steps,
        )

        return {
            "config": config,
            "metrics": metrics,
            "history": history,
            "W": W,
            "S": S,
            "W_star": W_star,
            "S_star": S_star,
            "eigenvalues": eigenvalues,
            "eigenvalues_star": eigenvalues_star,
            "model_state_dict": model.state_dict(),
            "actual_n_train": actual_n_train,
            "config_suffix": config_suffix,
        }

    finally:
        finish_wandb(wandb_module)



def save_run_plots(results: dict, run_dir: Path) -> None:
    suffix = results["config_suffix"]
    config = results["config"]
    actual_n_train = results["actual_n_train"]
    metrics = results["metrics"]

    S = results["S"]
    S_star = results["S_star"]
    eigenvalues = results["eigenvalues"]
    eigenvalues_star = results["eigenvalues_star"]
    history = results["history"]
    d = config["data"]["d"]
    r = config["model"]["r"]
    r_star = config["teacher"].get("r_star") if config["teacher"].get("r_star") is not None else d

    fig, _ = plots.plot_eigenvalues(
        eigenvalues,
        title=plots.build_teacher_attention_plot_title(
            metric_title=r"Sorted eigenvalues of learned matrix $S$",
            config=config,
            actual_n_train=actual_n_train,
        ),
    )
    fig.savefig(run_dir / f"eigenvalues__{suffix}.png", bbox_inches="tight")
    plt.close(fig)

    fig, _ = plots.plot_eigenvalues(
        eigenvalues_star,
        title=plots.build_teacher_attention_plot_title(
            metric_title=r"Sorted eigenvalues of teacher matrix $S^\star$",
            config=config,
            actual_n_train=actual_n_train,
        ),
    )
    fig.savefig(run_dir / f"eigenvalues_star__{suffix}.png", bbox_inches="tight")
    plt.close(fig)

    fig, _ = plots.plot_eigenvalues_comparison(
        eigenvalues,
        eigenvalues_star,
        title=plots.build_teacher_attention_plot_title(
            metric_title=r"Sorted eigenvalues of $S$ and $S^\star$",
            config=config,
            actual_n_train=actual_n_train,
        ),
    )
    fig.savefig(run_dir / f"eigenvalues_comparison__{suffix}.png", bbox_inches="tight")
    plt.close(fig)

    fig, _ = plots.plot_eigenvalue_histogram(
        eigenvalues,
        title=plots.build_teacher_attention_plot_title(
            metric_title=r"Eigenvalue histogram of learned matrix $S$",
            config=config,
            actual_n_train=actual_n_train,
        ),
    )
    fig.savefig(run_dir / f"eigenvalue_histogram__{suffix}.png", bbox_inches="tight")
    plt.close(fig)

    fig, _ = plots.plot_eigenvalue_histogram(
        eigenvalues_star,
        title=plots.build_teacher_attention_plot_title(
            metric_title=r"Eigenvalue histogram of teacher matrix $S^\star$",
            config=config,
            actual_n_train=actual_n_train,
        ),
    )
    fig.savefig(run_dir / f"eigenvalue_histogram_star__{suffix}.png", bbox_inches="tight")
    plt.close(fig)

    fig, _ = plots.plot_matrix_heatmap(
        S,
        title=plots.build_teacher_attention_plot_title(
            metric_title=r"Heatmap of learned matrix $S$",
            config=config,
            actual_n_train=actual_n_train,
        ),
    )
    fig.savefig(run_dir / f"S_heatmap__{suffix}.png", bbox_inches="tight")
    plt.close(fig)

    fig, _ = plots.plot_matrix_heatmap(
        S_star,
        title=plots.build_teacher_attention_plot_title(
            metric_title=r"Heatmap of teacher matrix $S^\star$",
            config=config,
            actual_n_train=actual_n_train,
        ),
    )
    fig.savefig(run_dir / f"S_star_heatmap__{suffix}.png", bbox_inches="tight")
    plt.close(fig)

    fig, _ = plots.plot_training_history(
        history,
        title=plots.build_teacher_attention_plot_title(
            metric_title="Training convergence without baselines",
            config=config,
            actual_n_train=actual_n_train,
        ),
        bayes_population_risk=None,
        ridge_population_risk=None,
        pca_population_risk=None,
        show_objective=True,
    )
    fig.savefig(run_dir / f"training_convergence_no_baselines__{suffix}.png", bbox_inches="tight")
    plt.close(fig)

    fig, _ = plots.plot_training_history(
        history,
        title=plots.build_teacher_attention_plot_title(
            metric_title="Training convergence",
            config=config,
            actual_n_train=actual_n_train,
        ),
        bayes_population_risk=None,
        ridge_population_risk=metrics.get("ridge_population_risk"),
        pca_population_risk=metrics.get("pca_population_risk"),
        show_objective=True,
    )
    fig.savefig(run_dir / f"training_convergence_RR_PCA__{suffix}.png", bbox_inches="tight")
    plt.close(fig)

    recovery_config_label = plots.format_teacher_attention_config_label(
        config=config,
        actual_n_train=actual_n_train,
        include_seed=False,
    )

    for name, fig in plots.plot_teacher_recovery_history(
        history,
        title_prefix=recovery_config_label,
        d = d,
    ):
        fig.savefig(run_dir / f"{name}_d{d}_r_star{r_star}__{suffix}.png", bbox_inches="tight")
        plt.close(fig)


def save_experiment_outputs(results: dict, run_dir: Path) -> None:
    suffix = results["config_suffix"]

    save_json(results["config"], run_dir / f"config__{suffix}.json")
    save_json(results["metrics"], run_dir / f"metrics__{suffix}.json")
    save_json(results["history"], run_dir / f"history__{suffix}.json")

    np.save(run_dir / f"W__{suffix}.npy", results["W"])
    np.save(run_dir / f"S__{suffix}.npy", results["S"])
    np.save(run_dir / f"W_star__{suffix}.npy", results["W_star"])
    np.save(run_dir / f"S_star__{suffix}.npy", results["S_star"])
    np.save(run_dir / f"eigenvalues__{suffix}.npy", results["eigenvalues"])
    np.save(run_dir / f"eigenvalues_star__{suffix}.npy", results["eigenvalues_star"])

    torch.save(results["model_state_dict"], run_dir / f"model_state__{suffix}.pt")
    save_run_plots(results, run_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one SPOC teacher-attention experiment.")
    parser.add_argument("--config", type=str, required=True, help="Path to yaml config file.")
    parser.add_argument("--alpha", type=float, default=None, help="Override alpha.")
    parser.add_argument(
        "--n-train",
        type=int,
        default=None,
        help="Override training set size. If provided, overrides alpha.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Override master seed.")
    parser.add_argument("--save-root", type=str, default=None, help="Override save root directory.")
    parser.add_argument("--run-name", type=str, default=None, help="Override run name.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    try:
        config = load_config(args.config)

        if args.save_root is not None:
            config.setdefault("experiment", {})
            config["experiment"]["save_root"] = args.save_root
        else:
            if "save_root" not in config.get("experiment", {}):
                config_name = Path(args.config).stem
                config.setdefault("experiment", {})
                config["experiment"]["save_root"] = f"results/individual/{config_name}"

        config = apply_overrides(
            config=config,
            alpha=args.alpha,
            n_train=args.n_train,
            seed=args.seed,
            save_root=None,
            run_name=args.run_name,
        )

        # backward compatibility, old configs contain experiment.seed only, new ones contain experiment.master_seed only
        experiment_cfg = config.setdefault("experiment", {})
        if args.seed is not None:
            experiment_cfg["master_seed"] = int(args.seed)
            experiment_cfg["seed"] = int(args.seed)
        else:
            if "master_seed" not in experiment_cfg or experiment_cfg["master_seed"] is None:
                experiment_cfg["master_seed"] = int(experiment_cfg.get("seed", 0))
            if "seed" not in experiment_cfg or experiment_cfg["seed"] is None:
                experiment_cfg["seed"] = int(experiment_cfg["master_seed"])

        validate_config(config)

        run_dir = create_run_dir(PROJECT_ROOT, config)
        results = run_experiment(config)
        save_experiment_outputs(results, run_dir)

        print(f"Saved run to: {run_dir}")
        print(json.dumps(results["metrics"], indent=2))

    except Exception as e:
        print(f"[ERROR] Run failed for config: {args.config}")
        print(str(e))
        raise


if __name__ == "__main__":
    main()