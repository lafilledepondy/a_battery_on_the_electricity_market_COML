import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    from pathlib import Path
    import marimo as mo
    import pandas as pd

    ROOT = Path(__file__).resolve().parent.parent
    RESULTS_DIR = ROOT / "results"
    FIGURES_DIR = RESULTS_DIR / "figures"
    TABLES_DIR = RESULTS_DIR / "tables"
    return FIGURES_DIR, ROOT, TABLES_DIR, mo, pd


@app.cell
def _(mo):
    mo.md(r"""
    # Une batterie sur le marché de l'électricité
    ### Predict-Then-Optimize (PTO) vs. Decision-Focused Learning (DFL)

    TODO **Objectif :** Comparer l'impact de différentes fonctions de perte lors de l'entraînement d'un modèle de prédiction de prix sur le **profit / regret d'arbitrage d'une batterie** sur le marché day-ahead.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## 1. Contexte et problématique

    Un opérateur de batterie participe au **marché de l'électricité day-ahead (24h)** :
    - Avant le début de la journée, il observe des **variables contextuelles** $x$ (TODO, etc.).
    - Les vrais prix horaires $\pi \in \mathbb{R}^{24}$ sont **inconnus** au moment de la décision.
    - Un modèle $\phi_w(x)$ prédit les prix $\hat{\pi}$, qui sont ensuite donnés à un **programme linéaire (LP)** pour décider des cycles de charge/décharge.

    **Question centrale :**
    > *TODO*
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### DATA: TODO
    """)
    return


@app.cell(hide_code=True)
def _(ROOT, pd):
    data_path = ROOT / "data" / "dataset.csv"
    df = pd.read_csv(data_path)
    df
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Explanation TODO
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## 2. Modèle d'optimisation de la batterie (LP)

    **Paramètres :**
    - Capacité de la batterie : $S = 10{,}0\ \text{MWh}$
    - Puissance maximale de charge / décharge : $R = 2{,}0\ \text{MW/h}$
    - Horizon : $T = 24\ \text{heures}$ (1 jour), évalué sur $n_{\text{jours}} = 100$

    **Variables de décision :**
    - $s_t \in [0, S]$ : état de charge de la batterie à l'instant $t$ (MWh)
    - $u_t \in [0, R]$ : puissance de charge à l'instant $t$ (MW)
    - $v_t \in [0, R]$ : puissance de décharge à l'instant $t$ (MW)


    **Modelisation mathématique :**
    \begin{align}
    \max_{u,v,s} \quad & \sum_{t=1}^{T}\pi_t(v_t-u_t) \\
    \text{s.t.} \quad
    & s_t = s_{t-1}+u_t-v_t, && t=1,\ldots,T \\
    & 0 \leq s_t \leq S, && t=1,\ldots,T \\
    & 0 \leq u_t \leq R, && t=1,\ldots,T \\
    & 0 \leq v_t \leq R, && t=1,\ldots,T
    \end{align}


    (1) L'objectif est de maximiser le profit d'arbitrage.

    (2) Dynamique de l'état de charge : $s_t = s_{t-1} + u_t - v_t$.

    (3) Bornes de capacité : $0 \le s_t \le S$.

    (4), (5) Limites de charge/décharge : $0 \le u_t \le R$, $0 \le v_t \le R$.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## 3. Les trois approches comparées

    | Approche | Fonction de perte | Principe d'entraînement |
    |---|---|---|
    | **PTO** | **MSE** | TODO |
    | **DFL — SPO+** | **TODO** | TODO |
    | **DFL — Fenchel-Young** | **Fenchel-Young Loss** | TODO |

    **Métriques d'évaluation :**
    - **Regret (%) :** Écart entre le profit oracle (avec les vrais prix $\pi$) et le profit obtenu avec les prix prédits $\hat{\pi}$, normalisé par le profit oracle.
    - **MSE :** Précision de prédiction dans l'espace des prix.
    - **Temps d'entraînement (s) :** Coût de calcul de chaque méthode.
    """)
    return


@app.cell(hide_code=True)
def _(TABLES_DIR, mo, pd):
    summary_path = TABLES_DIR / "experiment_summary.csv"
    summary_df = pd.read_csv(summary_path)

    mo.vstack(
        [
            mo.md(
                text=r"""
                ---
                ## 4. Résultats globaux

                ### 5.1 Comparaison globale des méthodes
                """
            )   ,     
            mo.ui.table(summary_df),
            mo.md(
                r"""
                **Premières observations :**
                - **MSE (PTO)** obtient le regret moyen le plus bas (**39,61 % ± 0,55 %**) et le temps d'entraînement le plus court (**0,19 s**).
                - **SPO+** obtient **42,65 % ± 0,92 %** de regret (~3× plus lent que MSE, **0,56 s**).
                - **Fenchel-Young** obtient **44,41 % ± 3,04 %** de regret avec une variance et un temps de calcul plus élevés (**3,86 s**).
                """
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(FIGURES_DIR, mo):
    def show_fig(filename, caption):
        path = FIGURES_DIR / filename
        if path.exists():
            return mo.vstack([mo.image(src=str(path), width=850), mo.md(f"*{caption}*")])
        return mo.md(f"> Figure manquante : `{filename}`")

    return (show_fig,)


@app.cell(hide_code=True)
def _(mo, show_fig):
    mo.vstack(
        [
            mo.md(
                r"""
                ---
                ## 5. Principaux résultats visuels

                ### 5.1 Comparaison globale des méthodes
                """
            ),
            show_fig(
                "experiment_comparison.png",
                "Comparaison du regret, de la MSE et du temps d'entraînement entre MSE, SPO+ et Fenchel-Young.",
            ),
            mo.md("### 5.2 Distribution du regret et intervalles de confiance"),
            show_fig(
                "regret_distribution_and_confidence.png",
                "Distribution du regret sur les exécutions, montrant une variance plus faible pour MSE et SPO+ que pour Fenchel-Young.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo, show_fig):
    mo.vstack(
        [
            mo.md(
                r"""
                ---
                ## 6. Qualité des décisions et comportement sur le marché

                ### 6.1 Profit cumulé au fil du temps
                """
            ),
            show_fig(
                "cumulative_profit.png",
                "Profit cumulé obtenu par chaque stratégie sur l'horizon d'évaluation.",
            ),
            mo.md("### 6.2 Planning de charge / décharge de la batterie"),
            show_fig(
                "battery_schedules.png",
                "Exemples de plannings horaires de charge et de décharge induits par chaque prédicteur.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo, show_fig):
    mo.vstack(
        [
            mo.md(
                r"""
                ---
                ## 7. Diagnostics : pourquoi MSE fait-il mieux ici ?

                ### 7.1 Erreur de prédiction (MSE) vs. Regret de décision
                """
            ),
            show_fig(
                "mse_vs_regret.png",
                "Relation entre MSE et regret : on observe de très fortes valeurs aberrantes de MSE pour MSE/SPO+, alors que Fenchel-Young reste beaucoup plus concentré en MSE.",
            ),
            mo.md("### 7.2 Comportement des gradients Fenchel-Young"),
            show_fig(
                "fy_gradient_insight.png",
                "Analyse du comportement des gradients de Fenchel-Young pendant l'entraînement.",
            ),
            mo.md("### 7.3 Importance des variables"),
            show_fig(
                "feature_importance.png",
                "Importance relative des variables contextuelles pour la prédiction des prix.",
            ),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## 8. Discussion, limites et pistes d'amélioration
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
 
    """)
    return


if __name__ == "__main__":
    app.run()
