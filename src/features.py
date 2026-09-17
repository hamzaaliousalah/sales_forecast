"""
features.py
============
Transforme un historique de ventes en features exploitables par un modèle
de prévision. C'est la partie la plus importante d'un projet de forecasting :
un modèle ML classique (XGBoost) ne "comprend" pas le temps nativement,
il faut donc lui donner des indices explicites via des features.

Techniques utilisées (standards de l'industrie retail/supply chain) :
- Lag features : la valeur d'il y a 1 jour, 7 jours, 14 jours, 28 jours
- Rolling features : moyenne/écart-type mobile sur les 7 et 28 derniers jours
- Features calendaires : jour de la semaine, mois, weekend, jour férié
"""

import pandas as pd
import numpy as np

LAGS = [1, 7, 14, 28]
ROLLING_WINDOWS = [7, 28]

HOLIDAYS = {
    "2023-12-25", "2023-12-26", "2023-01-01", "2023-07-01", "2023-11-24",
    "2024-12-25", "2024-12-26", "2024-01-01", "2024-07-01", "2024-11-29",
    "2025-12-25", "2025-12-26", "2025-01-01", "2025-07-01", "2025-11-28",
}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prend un DataFrame trié par (store, category, date) et ajoute les
    colonnes de features. Doit être appelé sur l'historique COMPLET
    (pas juste sur le futur) car les lags ont besoin du passé.
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["store", "category", "date"]).reset_index(drop=True)

    group_cols = ["store", "category"]

    # --- Lag features : ventes il y a N jours, PAR magasin/catégorie ---
    for lag in LAGS:
        df[f"lag_{lag}"] = df.groupby(group_cols)["sales"].shift(lag)

    # --- Rolling features : calculées sur le passé uniquement (shift(1) avant
    # rolling pour éviter la fuite de données : on ne doit jamais utiliser
    # la valeur du jour même pour prédire ce même jour) ---
    for window in ROLLING_WINDOWS:
        df[f"rolling_mean_{window}"] = (
            df.groupby(group_cols, group_keys=False)["sales"]
            .apply(lambda s: s.shift(1).rolling(window).mean())
        )
        df[f"rolling_std_{window}"] = (
            df.groupby(group_cols, group_keys=False)["sales"]
            .apply(lambda s: s.shift(1).rolling(window).std())
        )

    # --- Features calendaires ---
    df["day_of_week"] = df["date"].dt.dayofweek
    df["day_of_month"] = df["date"].dt.day
    df["month"] = df["date"].dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_holiday"] = df["date"].dt.strftime("%Y-%m-%d").isin(HOLIDAYS).astype(int)

    # One-hot pour store/category
    df = pd.get_dummies(df, columns=["store", "category"], prefix=["store", "cat"])

    return df


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    lag_cols = [f"lag_{l}" for l in LAGS]
    rolling_cols = [f"rolling_mean_{w}" for w in ROLLING_WINDOWS] + [f"rolling_std_{w}" for w in ROLLING_WINDOWS]
    calendar_cols = ["day_of_week", "day_of_month", "month", "is_weekend", "is_holiday"]
    dummy_cols = [c for c in df.columns if c.startswith("store_") or c.startswith("cat_")]
    return lag_cols + rolling_cols + calendar_cols + dummy_cols
