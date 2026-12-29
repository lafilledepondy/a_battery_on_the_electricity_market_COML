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

    n_jours = 100
    n_heures = 24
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
def _(df, heures, n_heures, n_jours, n_lignes, np, rng):
    # pi and prixMoyenJourPrecedent

    base_price = 50
    alpha = 0.3

    hour_effect = 15 * np.cos(
        2 * np.pi * (heures - 18) / 24
    )

    season_effects = {
        "hiver": 15,
        "printemps": -5,
        "ete": -15,
        "automne": 10,
    }
    season_effect = df["saison"].map(season_effects).to_numpy()

    daylight = np.maximum(0.0, np.sin(np.pi * (heures - 6) / 12))
    base_weather_effects = {
        "soleil": 0.0,
        "nuageux": 2.0,
        "pluie": 4.0,
        "orage": 8.0,
        "tempete": 12.0,
    }
    base_weather = df["meteo"].map(base_weather_effects).to_numpy()
    solar_drop = np.where(df["meteo"].to_numpy() == "soleil", -12.0 * daylight, 0.0)
    weather_effect = base_weather + solar_drop

    confidence = df["indicateurDeConfiance"].to_numpy()
    noise_std = np.maximum(8 - 0.6 * confidence, 2)

    pi = np.zeros(n_lignes)
    previous_average = np.zeros(n_lignes)

    previous_day_price = rng.uniform(30, 70)

    for d in range(n_jours):
        start = d * n_heures
        end = start + n_heures

        previous_average[start:end] = previous_day_price

        previous_effect = alpha * (
            previous_day_price - base_price
        )

        noise = rng.normal(
            0,
            noise_std[start:end],
            n_heures
        )

        spikes = np.where(
            rng.random(n_heures) < 0.01,
            rng.uniform(80, 150, n_heures),
            0
        )

        pi[start:end] = (
            base_price
            + hour_effect[start:end]
            + season_effect[start:end]
            + weather_effect[start:end]
            + previous_effect
            + noise
            + spikes
        )

        previous_day_price = pi[start:end].mean()

    df["pi"] = pi
    df["prixMoyenJourPrecedent"] = previous_average
    return


@app.cell
def _(df):
    df
    return


@app.cell
def _(df):
    df.to_csv('../data/dataset.csv', index=False)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
