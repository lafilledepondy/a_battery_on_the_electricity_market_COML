import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import pandas as pd
    import numpy as np


    return np, pd


@app.cell
def _(pd):
    df = pd.DataFrame(columns=["date","heure","saison","prix du jour","indicateur de confiance","meteo","pi"])
    return


@app.cell
def _(np, pd):
    rng = np.random.default_rng(42)
    n_jours = 100
    n_heures = 24
    n_lignes = n_jours * n_heures
    dates = np.repeat(np.arange(1, n_jours + 1), n_heures)
    heures = np.tile(np.arange(n_heures), n_jours)
    saisons = np.repeat(np.arange(1, 5), 600)
    confiance_par_date = rng.integers(1, 11, size=n_jours)
    indicateur_confiance = np.repeat(confiance_par_date, n_heures)
    _meteo = rng.integers(1, 6, size=n_lignes)
    df_1 = pd.DataFrame({'date': dates, 'heure': heures, 'saison': saisons, 'prix du jour': 0, 'indicateur de confiance': indicateur_confiance, 'meteo': _meteo, 'pi': 0})
    return df_1, n_lignes, rng


@app.cell
def _(df_1, n_lignes, np, rng):
    _meteo = np.empty(n_lignes, dtype=int)
    _meteo[0] = rng.integers(1, 6)
    for t in range(1, n_lignes):
        borne_basse = max(1, _meteo[t - 1] - 2)
        borne_haute = min(5, _meteo[t - 1] + 2)
        _meteo[t] = rng.integers(borne_basse, borne_haute + 1)
    df_1['meteo'] = _meteo
    return


@app.cell
def _(df_1):
    df_1
    return


@app.cell
def _(df_1):
    df_1.to_csv('../data/dataset.csv', index=False)
    return


@app.cell
def _(df_1):
    print(df_1['meteo'].value_counts())
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
