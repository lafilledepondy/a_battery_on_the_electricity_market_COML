# assisted by AI

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.evaluation import normalized_regret


METHOD_COLORS = {
    "MSE": "tab:blue",
    "SPO+": "tab:orange",
    "Fenchel-Young": "tab:green",
}
METHODS = ["MSE", "SPO+", "Fenchel-Young"]


def _save_if_requested(fig: plt.Figure, save_path: Optional[Path]) -> None:
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")


def plot_validation_and_prices(
    all_results: list[dict],
    test_ds,
    day_idx: int = 0,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot validation regret (mean +- std across seeds) and predicted vs true prices."""
    fig, (ax_reg, ax_price) = plt.subplots(1, 2, figsize=(11, 4.2))

    for method in METHODS:
        runs = [r for r in all_results if r["method"] == method]
        if not runs:
            continue
        curves = np.array([r["history"]["val_regret"] for r in runs]) * 100.0
        mean_curve = curves.mean(axis=0)
        std_curve = curves.std(axis=0)
        epochs = np.arange(len(mean_curve))
        ax_reg.plot(epochs, mean_curve, label=method, color=METHOD_COLORS[method])
        if len(runs) > 1:
            ax_reg.fill_between(
                epochs,
                mean_curve - std_curve,
                mean_curve + std_curve,
                color=METHOD_COLORS[method],
                alpha=0.15,
            )

    ax_reg.set_xlabel("Epoch")
    ax_reg.set_ylabel("Validation regret (%)")
    ax_reg.set_title("Validation regret (mean ± std across seeds)")
    ax_reg.legend()

    hours = np.arange(test_ds.prices.shape[1])
    ax_price.plot(hours, test_ds.prices[day_idx].numpy(), "k--", lw=2, label="True price")
    for method in METHODS:
        r0 = next((r for r in all_results if r["method"] == method and r["seed"] == 0), None)
        if r0 is None:
            continue
        r0["model"].eval()
        with torch.no_grad():
            pred_pi = r0["model"](test_ds.features[day_idx : day_idx + 1])[0].numpy()
        ax_price.plot(hours, pred_pi, label=method, color=METHOD_COLORS[method])

    ax_price.set_xlabel("Hour")
    ax_price.set_ylabel("Price (€/MWh)")
    ax_price.set_title(f"Test day {test_ds.dates[day_idx]}: predicted vs true prices")
    ax_price.legend()
    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig


def plot_battery_schedules(
    all_results: list[dict],
    test_ds,
    solver,
    y_test_opt: torch.Tensor,
    s0: float = 0.0,
    day_idx: int = 0,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot net charge/discharge and state of charge for Oracle, MSE, SPO+, and FY."""
    true_pi = test_ds.prices[day_idx]
    hours = np.arange(len(true_pi))

    schedules = [("Oracle", y_test_opt[day_idx])]
    for method in METHODS:
        r0 = next((r for r in all_results if r["method"] == method and r["seed"] == 0), None)
        if r0 is None:
            continue
        r0["model"].eval()
        with torch.no_grad():
            c_hat = -r0["model"](test_ds.features[day_idx : day_idx + 1])[0]
        schedules.append((method, solver(c_hat)))

    fig, axes = plt.subplots(1, len(schedules), figsize=(3.8 * len(schedules), 3.6), sharey=True)
    if len(schedules) == 1:
        axes = [axes]

    for ax, (name, y) in zip(axes, schedules):
        y_np = y.detach().cpu().numpy()
        profit = float((true_pi * y).sum())
        soc = np.concatenate([[s0], s0 - np.cumsum(y_np)])

        bar_colors = ["tab:red" if val > 0 else "tab:green" for val in y_np]
        ax.bar(hours, y_np, color=bar_colors, alpha=0.65, label="Net discharge (v - u)")
        ax.axhline(0.0, color="0.4", lw=0.8)

        ax_soc = ax.twinx()
        ax_soc.plot(np.arange(len(soc)) - 0.5, soc, "k-o", ms=2.5, lw=1.4, label="SoC")
        ax_soc.set_ylim(-0.5, solver.S + 0.5)
        if ax is axes[-1]:
            ax_soc.set_ylabel("State of charge (MWh)")
        else:
            ax_soc.set_yticklabels([])

        ax.set_title(f"{name}\nProfit: {profit:.1f} €", fontsize=10)
        ax.set_xlabel("Hour")
        if ax is axes[0]:
            ax.set_ylabel("Net discharge (MW)")

    fig.suptitle(f"Test day {test_ds.dates[day_idx]}: battery decisions & state of charge", y=1.03)
    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig


def plot_fy_gradient_insight(
    all_results: list[dict],
    ds,
    solver,
    y_opt: torch.Tensor,
    epsilon: float = 3.0,
    n_samples: int = 20,
    day_idx: int = 0,
    save_path: Optional[Path] = None,
) -> Optional[plt.Figure]:
    """Visualize inside Fenchel-Young: y_bar vs perturbed E[y*(c_hat + eps*Z)] and gradient."""
    r0 = next((r for r in all_results if r["method"] == "Fenchel-Young" and r["seed"] == 0), None)
    if r0 is None:
        return None

    model = r0["model"]
    model.eval()
    with torch.no_grad():
        c_hat = -model(ds.features[day_idx : day_idx + 1])[0]

    Z = torch.randn(n_samples, *c_hat.shape, device=c_hat.device, dtype=c_hat.dtype)
    perturbed_c = c_hat.unsqueeze(0) + epsilon * Z
    y_samples = solver(perturbed_c)
    y_eps = y_samples.mean(dim=0).numpy()
    y_bar = y_opt[day_idx].numpy()
    grad_pi = -(y_eps - y_bar)  # dL/dpi_hat = -(y_eps - y_bar) since c_hat = -pi_hat

    hours = np.arange(len(y_bar))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8))

    ax1.step(hours, y_bar, where="mid", color="black", lw=2, label=r"Oracle $\bar{y}$")
    ax1.step(hours, y_eps, where="mid", color="tab:green", lw=2, label=r"Perturbed $\hat{y}_\varepsilon(\hat{c})$")
    ax1.set_title("Target vs. perturbed LP expectation")
    ax1.set_xlabel("Hour")
    ax1.set_ylabel("Net discharge (MW)")
    ax1.legend()

    colors = ["tab:blue" if g >= 0 else "tab:red" for g in grad_pi]
    ax2.bar(hours, grad_pi, color=colors, alpha=0.75)
    ax2.axhline(0.0, color="0.4", lw=0.8)
    ax2.set_title(r"Price gradient $-\nabla_{\hat{c}}\mathcal{L} = \bar{y} - \hat{y}_\varepsilon$")
    ax2.set_xlabel("Hour")
    ax2.set_ylabel("Gradient signal on $\\hat{\\pi}$")

    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig


def _compute_method_importances(
    all_results: list[dict],
    x_sample: torch.Tensor,
) -> dict[str, np.ndarray]:
    """Compute mean L2-normalized feature importance per method across seeds."""
    by_method: dict[str, np.ndarray] = {}
    for method in METHODS:
        runs = [r for r in all_results if r["method"] == method]
        if not runs:
            continue

        importances = []
        for r in runs:
            model = r["model"]
            model.eval()
            if len(model.net) == 1 and isinstance(model.net[0], torch.nn.Linear):
                w = model.net[0].weight.detach().squeeze(0).abs().numpy()
            else:
                x_in = x_sample.detach().clone().requires_grad_(True)
                out = model(x_in).sum()
                out.backward()
                w = x_in.grad.abs().mean(dim=(0, 1)).detach().numpy()
            norm = np.linalg.norm(w)
            importances.append(w / max(norm, 1e-8))

        by_method[method] = np.mean(importances, axis=0)
    return by_method


def plot_feature_importance(
    all_results: list[dict],
    feature_names: list[str],
    x_sample: torch.Tensor,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Compare normalized feature importance (weights for Linear, |d pi_hat / dx| for MLP)."""
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x_idx = np.arange(len(feature_names))
    width = 0.25
    by_method = _compute_method_importances(all_results, x_sample)

    for i, method in enumerate(METHODS):
        if method not in by_method:
            continue
        ax.bar(x_idx + (i - 1) * width, by_method[method], width=width, label=method, color=METHOD_COLORS[method])

    ax.set_xticks(x_idx)
    ax.set_xticklabels(feature_names, rotation=35, ha="right")
    ax.set_ylabel("Normalized importance")
    ax.set_title("Inside the ML model: relative feature importance")
    ax.legend()
    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig


def plot_feature_importance_pie(
    all_results: list[dict],
    feature_names: list[str],
    x_sample: torch.Tensor,
    save_path: Optional[Path] = None,
    min_slice_pct: float = 3.0,
) -> plt.Figure:
    """Plot per-method pie charts of each feature's relative contribution."""
    by_method = _compute_method_importances(all_results, x_sample)
    methods = [m for m in METHODS if m in by_method]
    fig, axes = plt.subplots(1, max(len(methods), 1), figsize=(4.8 * max(len(methods), 1), 4.5))
    if len(methods) <= 1:
        axes = [axes]

    cmap = plt.get_cmap("tab20")
    color_map = {name: cmap(idx % 20) for idx, name in enumerate(feature_names)}
    color_map["Other"] = "lightgray"

    for ax, method in zip(axes, methods):
        imp = by_method[method]
        total = max(float(imp.sum()), 1e-8)
        pcts = 100.0 * imp / total

        labels, sizes, colors = [], [], []
        other_pct = 0.0
        for name, pct in zip(feature_names, pcts):
            if pct < min_slice_pct:
                other_pct += float(pct)
            else:
                labels.append(name)
                sizes.append(float(pct))
                colors.append(color_map[name])
        if other_pct > 0.0:
            labels.append("Other")
            sizes.append(other_pct)
            colors.append(color_map["Other"])

        ax.pie(
            sizes,
            labels=labels,
            colors=colors,
            autopct=lambda p: f"{p:.1f}%" if p >= 4.0 else "",
            startangle=90,
            pctdistance=0.72,
            textprops={"fontsize": 8},
        )
        ax.set_title(method)

    fig.suptitle("Feature contribution share by training method", fontsize=12)
    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig


def plot_mse_vs_regret(
    all_results: list[dict],
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Scatter plot of test price MSE vs. test decision regret across all runs."""
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for method in METHODS:
        runs = [r for r in all_results if r["method"] == method]
        if not runs:
            continue
        mses = [r["test_mse"] for r in runs]
        regrets = [100.0 * r["test_regret"] for r in runs]
        ax.scatter(mses, regrets, label=method, color=METHOD_COLORS[method], s=60, alpha=0.85)

    ax.set_xlabel("Test Price MSE")
    ax.set_ylabel("Test Regret (%)")
    ax.set_title("Prediction accuracy (MSE) vs. decision quality (Regret)")
    ax.legend()
    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig


def plot_cumulative_profit(
    all_results: list[dict],
    test_ds,
    solver,
    y_test_opt: torch.Tensor,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot cumulative realized profit (€) over the test days (mean across seeds)."""
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    days = np.arange(1, len(test_ds.dates) + 1)

    oracle_daily = (test_ds.prices * y_test_opt).sum(dim=-1).numpy()
    oracle_cum = np.cumsum(oracle_daily)
    ax.plot(days, oracle_cum, "k--", lw=2, label=f"Oracle ({oracle_cum[-1]:.0f} €)")

    for method in METHODS:
        runs = [r for r in all_results if r["method"] == method]
        if not runs:
            continue
        cum_runs = []
        for r in runs:
            r["model"].eval()
            with torch.no_grad():
                y_pred = solver(-r["model"](test_ds.features))
            daily_profit = (test_ds.prices * y_pred).sum(dim=-1).numpy()
            cum_runs.append(np.cumsum(daily_profit))
        mean_cum = np.mean(cum_runs, axis=0)
        ax.plot(days, mean_cum, label=f"{method} ({mean_cum[-1]:.0f} €)", color=METHOD_COLORS[method])

    ax.set_xlabel("Test day index")
    ax.set_ylabel("Cumulative profit (€)")
    ax.set_title("Cumulative profit over the test split")
    ax.legend()
    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig


def plot_regret_distribution_and_confidence(
    all_results: list[dict],
    test_ds,
    solver,
    y_test_opt: torch.Tensor,
    raw_confidence: Optional[np.ndarray] = None,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot per-day regret boxplot and regret vs. confidence indicator."""
    fig, (ax_box, ax_conf) = plt.subplots(1, 2, figsize=(11, 4.2))

    per_day_by_method = {}
    for method in METHODS:
        runs = [r for r in all_results if r["method"] == method]
        if not runs:
            continue
        day_regrets = []
        for r in runs:
            r["model"].eval()
            with torch.no_grad():
                y_pred = solver(-r["model"](test_ds.features))
            reg = normalized_regret(y_pred, test_ds.costs, y_test_opt).numpy() * 100.0
            day_regrets.append(reg)
        per_day_by_method[method] = np.mean(day_regrets, axis=0)  # mean across seeds per test day

    labels = list(per_day_by_method.keys())
    bp = ax_box.boxplot([per_day_by_method[m] for m in labels], tick_labels=labels, patch_artist=True)
    for patch, m in zip(bp["boxes"], labels):
        patch.set_facecolor(METHOD_COLORS[m])
        patch.set_alpha(0.55)
    ax_box.set_ylabel("Test regret (%)")
    ax_box.set_title("Per-day test regret distribution")

    if raw_confidence is not None:
        for m in labels:
            ax_conf.scatter(raw_confidence, per_day_by_method[m], label=m, color=METHOD_COLORS[m], alpha=0.8)
        ax_conf.set_xlabel("Confidence indicator (higher = less price noise)")
        ax_conf.set_ylabel("Mean test regret (%)")
        ax_conf.set_title("Test regret vs. confidence indicator")
        ax_conf.legend()
    else:
        ax_conf.axis("off")

    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig


def plot_mlp_activations(
    all_results: list[dict],
    test_ds,
    day_idx: int = 0,
    save_path: Optional[Path] = None,
) -> Optional[plt.Figure]:
    """Plot 24 x hidden_dim first-layer ReLU activations on a test day (MLP only)."""
    models = []
    for method in METHODS:
        r0 = next((r for r in all_results if r["method"] == method and r["seed"] == 0), None)
        if r0 is None or len(r0["model"].net) <= 1:
            continue
        models.append((method, r0["model"]))

    if not models:
        return None

    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.8), sharey=True)
    if len(models) == 1:
        axes = [axes]

    x_day = test_ds.features[day_idx]
    for ax, (method, model) in zip(axes, models):
        model.eval()
        with torch.no_grad():
            act = model.net[:2](x_day).numpy()  # (24, hidden_dim)
        im = ax.imshow(act, aspect="auto", cmap="viridis")
        ax.set_title(f"{method} (layer 1 ReLU)")
        ax.set_xlabel("Hidden neuron")
        if ax is axes[0]:
            ax.set_ylabel("Hour")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(f"Inside the MLP on test day {test_ds.dates[day_idx]}", y=1.02)
    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig


def plot_varied_factor_comparison(
    tables_dir: Path,
    save_path: Optional[Path] = None,
) -> Optional[plt.Figure]:
    """Plot mean +- std test regret comparing saved Linear vs. MLP summaries (or available ones)."""
    available = {}
    for label, fname in [("Linear", "experiment_summary_linear.csv"), ("MLP", "experiment_summary_mlp.csv")]:
        fpath = tables_dir / fname
        if fpath.exists():
            available[label] = pd.read_csv(fpath)

    if not available:
        return None

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x_idx = np.arange(len(METHODS))
    n_groups = len(available)
    width = 0.35 if n_groups > 1 else 0.5

    for g_idx, (label, df) in enumerate(available.items()):
        means, stds = [], []
        for m in METHODS:
            row = df[df["method"] == m]
            means.append(float(row["regret_mean_pct"].iloc[0]) if not row.empty else 0.0)
            stds.append(float(row["regret_std_pct"].iloc[0]) if not row.empty and pd.notna(row["regret_std_pct"].iloc[0]) else 0.0)
        offset = (g_idx - (n_groups - 1) / 2.0) * width
        ax.bar(x_idx + offset, means, yerr=stds, width=width, capsize=4, label=label, alpha=0.85)

    ax.set_xticks(x_idx)
    ax.set_xticklabels(METHODS)
    ax.set_ylabel("Test regret (%)")
    ax.set_title("Varied factor comparison (mean ± std across seeds)")
    ax.legend()
    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig
