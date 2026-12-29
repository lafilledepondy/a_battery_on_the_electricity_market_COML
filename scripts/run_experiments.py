import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="Battery DFL Experiments")


@app.cell(hide_code=True)
def _():
    import sys
    import time
    from pathlib import Path

    ROOT = Path(__file__).resolve().parent.parent
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    import marimo as mo
    import pandas as pd
    import torch

    from src.battery_solver import BatterySolver
    from src.data_loader import load_battery_params, load_daily_data, split_daily_data
    from src.evaluation import evaluate
    from src.loss_functions import fenchel_young_loss, spo_plus_loss
    from src.price_prediction_model import PricePredictionModel
    from src.utils import (
        plot_battery_schedules,
        plot_cumulative_profit,
        plot_feature_importance,
        plot_feature_importance_pie,
        plot_fy_gradient_insight,
        plot_mlp_activations,
        plot_mse_vs_regret,
        plot_regret_distribution_and_confidence,
        plot_validation_and_prices,
        plot_varied_factor_comparison,
    )

    return (
        BatterySolver,
        PricePredictionModel,
        ROOT,
        evaluate,
        fenchel_young_loss,
        load_battery_params,
        load_daily_data,
        mo,
        pd,
        plot_battery_schedules,
        plot_cumulative_profit,
        plot_feature_importance,
        plot_feature_importance_pie,
        plot_fy_gradient_insight,
        plot_mlp_activations,
        plot_mse_vs_regret,
        plot_regret_distribution_and_confidence,
        plot_validation_and_prices,
        plot_varied_factor_comparison,
        split_daily_data,
        spo_plus_loss,
        time,
        torch,
    )


@app.cell(hide_code=True)
def _(mo):
    model_type = mo.ui.dropdown({"MLP (64, 64)": "mlp", "Linear": "linear"}, value="MLP (64, 64)", label="Model architecture")
    epochs_ui = mo.ui.number(start=5, stop=200, value=30, label="Epochs")
    lr_ui = mo.ui.dropdown({"1e-2": 1e-2, "1e-3": 1e-3, "5e-4": 5e-4}, value="1e-2", label="Learning rate")
    batch_size_ui = mo.ui.number(start=4, stop=64, value=16, label="Batch size (days)")
    epsilon_ui = mo.ui.slider(0.1, 5.0, step=0.1, value=1.0, show_value=True, label=r"FY $\varepsilon$")
    n_samples_ui = mo.ui.slider(1, 30, value=10, show_value=True, label=r"FY samples $M$")
    n_seeds_ui = mo.ui.number(start=1, stop=10, value=3, label="Number of seeds")
    run_button = mo.ui.run_button(label="Run experiments")

    mo.vstack([
        mo.hstack([model_type, epochs_ui, lr_ui, batch_size_ui], justify="start", gap=2),
        mo.hstack([epsilon_ui, n_samples_ui, n_seeds_ui], justify="start", gap=2),
        run_button,
    ])
    return (
        batch_size_ui,
        epochs_ui,
        epsilon_ui,
        lr_ui,
        model_type,
        n_samples_ui,
        n_seeds_ui,
    )


@app.cell
def _(ROOT, load_battery_params, load_daily_data, mo, split_daily_data):
    DATA_PATH = ROOT / "data" / "dataset.csv"
    PARAM_PATH = ROOT / "data" / "parameters.txt"
    RESULTS_DIR = ROOT / "results"

    S, R = load_battery_params(PARAM_PATH)
    s0 = 0.0
    dataset = load_daily_data(DATA_PATH, encode_features=True)
    train_ds, val_ds, test_ds = split_daily_data(dataset, train_ratio=0.7, val_ratio=0.15, seed=42)

    T = dataset.features.shape[1]
    input_dim = dataset.features.shape[2]
    mo.md(
        f"Loaded **{len(dataset.dates)} days** ($T={T}$, $p={input_dim}$ features, $S={S}$, $R={R}$): "
        f"train={len(train_ds.dates)}, val={len(val_ds.dates)}, test={len(test_ds.dates)}."
    )
    return (
        R,
        RESULTS_DIR,
        S,
        T,
        dataset,
        input_dim,
        s0,
        test_ds,
        train_ds,
        val_ds,
    )


@app.cell
def _(
    BatterySolver,
    PricePredictionModel,
    R,
    S,
    T,
    batch_size_ui,
    epochs_ui,
    epsilon_ui,
    evaluate,
    fenchel_young_loss,
    input_dim,
    lr_ui,
    model_type,
    n_samples_ui,
    n_seeds_ui,
    s0,
    spo_plus_loss,
    test_ds,
    time,
    torch,
    train_ds,
    val_ds,
):
    def build_model(seed: int) -> PricePredictionModel:
        torch.manual_seed(seed)
        hidden = (64, 64) if model_type.value == "mlp" else ()
        return PricePredictionModel(input_dim=input_dim, hidden_dims=hidden)

    def train_one(method: str, seed: int, solver: BatterySolver, y_train_opt, y_val_opt, y_test_opt):
        model = build_model(seed)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr_ui.value)
        n_epochs = int(epochs_ui.value)
        batch_size = int(batch_size_ui.value)
        eval_solver = lambda pi_hat: solver(-pi_hat)

        history = {
            "train_loss": [],
            "val_regret": [evaluate(model, (val_ds.features, val_ds.costs, y_val_opt), eval_solver)],
        }
        start = time.perf_counter()

        for _ in range(n_epochs):
            perm = torch.randperm(len(train_ds.dates))
            total_loss = 0.0
            for k in range(0, len(train_ds.dates), batch_size):
                idx = perm[k : k + batch_size]
                x_b = train_ds.features[idx]
                pi_b = train_ds.prices[idx]
                c_b = train_ds.costs[idx]
                y_b = y_train_opt[idx]

                pi_hat = model(x_b)
                if method == "MSE":
                    loss = ((pi_hat - pi_b) ** 2).mean()
                elif method == "SPO+":
                    loss = spo_plus_loss(-pi_hat, c_b, y_b, solver)
                elif method == "Fenchel-Young":
                    loss = fenchel_young_loss(
                        -pi_hat,
                        y_b,
                        solver,
                        epsilon=float(epsilon_ui.value),
                        n_samples=int(n_samples_ui.value),
                    )
                else:
                    raise ValueError(f"Unknown method: {method}")

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(idx)

            history["train_loss"].append(total_loss / len(train_ds.dates))
            history["val_regret"].append(evaluate(model, (val_ds.features, val_ds.costs, y_val_opt), eval_solver))

        elapsed = time.perf_counter() - start
        test_regret = evaluate(model, (test_ds.features, test_ds.costs, y_test_opt), eval_solver)
        with torch.no_grad():
            test_mse = ((model(test_ds.features) - test_ds.prices) ** 2).mean().item()

        return {
            "method": method,
            "seed": seed,
            "model": model,
            "history": history,
            "time_s": elapsed,
            "test_regret": test_regret,
            "test_mse": test_mse,
        }

    def run_all():
        methods = ["MSE", "SPO+", "Fenchel-Young"]
        seeds = list(range(int(n_seeds_ui.value)))
        all_results = []
        with BatterySolver(T=T, S=S, R=R, s0=s0) as solver:
            y_train_opt = solver(train_ds.costs)
            y_val_opt = solver(val_ds.costs)
            y_test_opt = solver(test_ds.costs)
            for method in methods:
                for seed in seeds:
                    all_results.append(train_one(method, seed, solver, y_train_opt, y_val_opt, y_test_opt))
        return all_results, y_test_opt

    return (run_all,)


@app.cell
def _(RESULTS_DIR, mo, model_type, pd, run_all):
    all_results, y_test_opt = run_all()

    rows = [
        {
            "method": r["method"],
            "seed": r["seed"],
            "test_regret_pct": round(100.0 * r["test_regret"], 2),
            "test_mse": round(r["test_mse"], 2),
            "time_s": round(r["time_s"], 2),
        }
        for r in all_results
    ]
    df_runs = pd.DataFrame(rows)
    df_summary = (
        df_runs.groupby("method", sort=False)
        .agg(
            regret_mean_pct=("test_regret_pct", "mean"),
            regret_std_pct=("test_regret_pct", "std"),
            mse_mean=("test_mse", "mean"),
            time_mean_s=("time_s", "mean"),
        )
        .reset_index()
        .round(2)
    )

    tables_dir = RESULTS_DIR / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    df_runs.to_csv(tables_dir / "experiment_runs.csv", index=False)
    df_summary.to_csv(tables_dir / "experiment_summary.csv", index=False)
    df_summary.to_csv(tables_dir / f"experiment_summary_{model_type.value}.csv", index=False)

    mo.vstack([
        mo.md("### Summary across seeds"),
        mo.ui.table(df_summary, selection=None),
        mo.md("### Per-seed runs"),
        mo.ui.table(df_runs, selection=None),
    ])
    return all_results, y_test_opt


@app.cell
def _(
    BatterySolver,
    R,
    RESULTS_DIR,
    S,
    T,
    all_results,
    dataset,
    epsilon_ui,
    mo,
    n_samples_ui,
    plot_battery_schedules,
    plot_cumulative_profit,
    plot_feature_importance,
    plot_feature_importance_pie,
    plot_fy_gradient_insight,
    plot_mlp_activations,
    plot_mse_vs_regret,
    plot_regret_distribution_and_confidence,
    plot_validation_and_prices,
    plot_varied_factor_comparison,
    s0,
    test_ds,
    y_test_opt,
):
    def render_plots():
        figures_dir = RESULTS_DIR / "figures"
        tables_dir = RESULTS_DIR / "tables"

        raw_conf = None
        if "indicateurDeConfiance" in dataset.feature_names:
            conf_col = dataset.feature_names.index("indicateurDeConfiance")
            test_indices = [dataset.dates.index(d) for d in test_ds.dates]
            raw_conf = dataset.features[test_indices, 0, conf_col].numpy()

        figs = [
            plot_validation_and_prices(all_results, test_ds, day_idx=0, save_path=figures_dir / "experiment_comparison.png"),
            plot_feature_importance(all_results, test_ds.feature_names, test_ds.features, save_path=figures_dir / "feature_importance.png"),
            plot_feature_importance_pie(all_results, test_ds.feature_names, test_ds.features, save_path=figures_dir / "feature_importance_pie.png"),
            plot_mse_vs_regret(all_results, save_path=figures_dir / "mse_vs_regret.png"),
        ]

        mlp_fig = plot_mlp_activations(all_results, test_ds, day_idx=0, save_path=figures_dir / "mlp_activations.png")
        if mlp_fig is not None:
            figs.append(mlp_fig)

        varied_fig = plot_varied_factor_comparison(tables_dir, save_path=figures_dir / "varied_factor_comparison.png")
        if varied_fig is not None:
            figs.append(varied_fig)

        with BatterySolver(T=T, S=S, R=R, s0=s0) as solver:
            figs.append(
                plot_battery_schedules(
                    all_results, test_ds, solver, y_test_opt, s0=s0, day_idx=0,
                    save_path=figures_dir / "battery_schedules.png",
                )
            )
            figs.append(
                plot_cumulative_profit(
                    all_results, test_ds, solver, y_test_opt,
                    save_path=figures_dir / "cumulative_profit.png",
                )
            )
            figs.append(
                plot_regret_distribution_and_confidence(
                    all_results, test_ds, solver, y_test_opt, raw_confidence=raw_conf,
                    save_path=figures_dir / "regret_distribution_and_confidence.png",
                )
            )
            fy_fig = plot_fy_gradient_insight(
                all_results, test_ds, solver, y_test_opt,
                epsilon=float(epsilon_ui.value), n_samples=int(n_samples_ui.value), day_idx=0,
                save_path=figures_dir / "fy_gradient_insight.png",
            )
            if fy_fig is not None:
                figs.append(fy_fig)
        return mo.vstack([mo.as_html(f) for f in figs])

    render_plots() if all_results else None
    return


if __name__ == "__main__":
    app.run()
