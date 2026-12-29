import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import pandas as pd
    import numpy as np

    return np, pd


@app.cell
def _(np):
    rng = np.random.default_rng(42)

    n_jours = 1
    n_heures = 3
    n_lignes = n_jours * n_heures
    return n_heures, n_jours, n_lignes, rng


@app.cell
def _(n_heures, n_jours, n_lignes, np, rng):
    dates = np.repeat(np.arange(1, n_jours + 1), n_heures)
    heures = np.tile(np.arange(n_heures), n_jours)

    saisons_labels = ("hiver", "printemps", "ete", "automne")
    jours_par_saison = max(1, n_jours // 4)
    saisons_par_date = np.repeat(saisons_labels, jours_par_saison)[:n_jours]
    saisons = np.repeat(saisons_par_date, n_heures)

    confiance_par_date = rng.integers(1, 11, size=n_jours)
    indicateur_confiance = np.repeat(confiance_par_date, n_heures)

    meteo_labels = ("soleil", "nuageux", "pluie", "orage", "tempete")
    seasonal_weather_weights = {
        "hiver": np.array([0.18, 0.40, 0.38, 0.030, 0.010]),
        "printemps": np.array([0.38, 0.36, 0.21, 0.047, 0.003]),
        "ete": np.array([0.62, 0.25, 0.08, 0.049, 0.001]),
        "automne": np.array([0.24, 0.38, 0.33, 0.042, 0.008]),
    }

    meteo_idx = np.empty(n_lignes, dtype=int)
    meteo_idx[0] = rng.choice(len(meteo_labels), p=seasonal_weather_weights[saisons[0]])

    for t in range(1, n_lignes):
        borne_basse = max(0, meteo_idx[t - 1] - 1)
        borne_haute = min(len(meteo_labels) - 1, meteo_idx[t - 1] + 1)
        candidates = np.arange(borne_basse, borne_haute + 1)
        weights = seasonal_weather_weights[saisons[t]][candidates]
        probs = weights / weights.sum()
        meteo_idx[t] = rng.choice(candidates, p=probs)

    meteo = np.array([meteo_labels[i] for i in meteo_idx])
    return dates, heures, indicateur_confiance, meteo, saisons


@app.cell
def _(dates, heures, indicateur_confiance, meteo, np, pd, saisons):
    df = pd.DataFrame({
        "date": dates,
        "heure": heures,
        "saison": saisons,
        "prixMoyenJourPrecedent": np.nan,
        "indicateurDeConfiance": indicateur_confiance,
        "meteo": meteo,
        "pi": np.nan
    })
    return (df,)


@app.cell
def _(df):
    # pi
    df["pi"] = [20, 50, 30]
    return


@app.cell
def _(df, rng):
    # prixMoyenJourPrecedent
    daily_average = df.groupby("date")["pi"].mean()

    previous_day_average = daily_average.shift(1)
    previous_day_average.iloc[0] = rng.uniform(30, 70) # Day 1: random initial price

    df["prixMoyenJourPrecedent"] = df["date"].map(previous_day_average)
    return


@app.cell
def _(df):
    df
    return


@app.cell
def _(df):
    df.to_csv('../data/dataset_toy.csv', index=False)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
