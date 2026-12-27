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

    saisons = np.repeat(np.arange(1, 5), 25 * n_heures)

    confiance_par_date = rng.integers(1, 11, size=n_jours)
    indicateur_confiance = np.repeat(confiance_par_date, n_heures)

    meteo = np.empty(n_lignes, dtype=int)

    meteo[0] = rng.integers(1, 6)

    for t in range(1, n_lignes):
        borne_basse = max(1, meteo[t - 1] - 2)
        borne_haute = min(5, meteo[t - 1] + 2)

        meteo[t] = rng.integers(borne_basse, borne_haute + 1)
    return dates, heures, indicateur_confiance, meteo, saisons


@app.cell
def _(dates, heures, indicateur_confiance, meteo, np, pd, saisons):
    df = pd.DataFrame({
        "date": dates,
        "heure": heures,
        "saison": saisons,
        "prixDuJour": np.nan,
        "indicateurDeConfiance": indicateur_confiance,
        "meteo": meteo,
        "pi": np.nan
    })
    return (df,)


@app.cell
def _(df):
    df
    return


@app.cell
def _(df):
    df.to_csv('../data/dataset.csv', index=False)
    return


@app.cell
def _(n_lignes, rng):
    """
    Option 1 : de generer rand entre 20 et 100 mais uniformément (=proba egale pour chaque valeur)

    Pros:
    - simple to implement/to understand for humans

    Cons:
    - no relationship between consecutive hours
    - no daily or seasonal patterns
    - not very realistic for electricity prices
    """
    pi_1 = rng.uniform(20, 100, size=n_lignes)
    print(pi_1[0:50])
    return


@app.cell
def _(heures, hour_effect, n_lignes, noise, np, rng):
    """ 
    Oprion 2 : prix depend de heure

    Pros: 
    - introduces a daily pattern
    - model can learn the relationship between heure and pi

    Cons:
    - model may learn a very simple relationship and obtain artificially good results
    - same pattern every day, no seasonal patterns
    """

    hour_effect_2 = np.array([
        -20, -20, -20, -20, -20, -20,  # 00-05
         10,  10,  10,  10,             # 06-09
          0,   0,   0,   0,   0, 0, 0, # 10-16
         25,  25,  25,  25,  25,       # 17-21
        -10, -10                       # 22-23
    ])

    base_price_2 = 50
    noise_2 = rng.normal(0, 5, size=n_lignes)

    pi_2 = base_price_2 + hour_effect[heures] + noise

    print(pi_2[0:50])
    return


@app.cell
def _(df, heures, np, rng):
    """
    Option 3 : prix depend des features

    Pros:
    - more natural && realistic
    - uses more features (heure, saison, meteo, indicateurDeConfiance) --> more complex relationship between features and pi

    Cons:
    - may be too simple for ML bsce it's linear
    """

    base_price = 50

    hour_effect = np.array([-20, -20, -20, -20, -20, -20,10,  10,  10,  10,0,   0,   0,   0,   0, 0, 0,25,  25,  25,  25,  25,-10, -10])

    season_effects = {1: 10,2: 5,3: -5,4: 15}
    season_effect = df["saison"].map(season_effects).to_numpy()

    weather_effects = {1: 0,2: 2,3: 5,4: 10,5: 15}
    weather_effect = df["meteo"].map(weather_effects).to_numpy()

    # Higher confidence means lower noise
    confidence = df["indicateurDeConfiance"].to_numpy()
    noise_std = 12 - confidence
    noise = rng.normal(0, noise_std)

    pi_3 = (base_price+ hour_effect[heures]+ season_effect+ weather_effect+ noise)

    print(pi_3[0:50])
    return hour_effect, noise


@app.cell
def _(df, heures, n_lignes, np, rng, saisons):
    """
    Option 4 : same as option 3 but with a non-linear relationship between features and pi
    """

    daily_effect_4 = 15 * np.cos(
        2 * np.pi * (heures - 18) / 24
    )

    season_effect_4 = np.array([
        15 if s == 1 else
        -5 if s == 2 else
        -15 if s == 3 else
        10
        for s in saisons])

    weather_effect_4 = 3 * ( df["meteo"] - 3 )**2

    noise_4 = rng.normal(0, 5, n_lignes)

    spikes_4 = np.where(
        rng.random(n_lignes) < 0.03,
        rng.uniform(50, 150, n_lignes),
        0
    )

    pi_4 = (50+ daily_effect_4+ season_effect_4+ weather_effect_4+ noise_4+ spikes_4)

    print(pi_4[0:10])
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
