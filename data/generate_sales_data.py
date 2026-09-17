"""
generate_sales_data.py
========================
Génère un historique de ventes quotidiennes réaliste pour plusieurs
magasins et catégories de produits, avec :
- une tendance de croissance
- une saisonnalité annuelle (ex: pics en décembre)
- une saisonnalité hebdomadaire (ex: plus de ventes le weekend)
- des effets de jours fériés
- du bruit aléatoire réaliste
- quelques vraies ANOMALIES injectées volontairement (pour tester la
  détection d'anomalies plus tard : ex. une rupture de stock, une
  promotion exceptionnelle)

Ce type de données imite ce qu'on trouve dans un vrai système de vente au
détail (retail) ou de gestion de chaîne logistique.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta

RNG = np.random.default_rng(7)

START_DATE = datetime(2023, 1, 1)
N_DAYS = 900  # un peu moins de 2.5 ans d'historique

STORES = ["Montreal-Centre", "Laval", "Quebec-City", "Longueuil"]
CATEGORIES = ["Electronique", "Epicerie", "Vetements", "Maison"]

# Jours fériés approximatifs (simplifié, pour la démo)
HOLIDAYS = {
    "2023-12-25", "2023-12-26", "2023-01-01", "2023-07-01", "2023-11-24",
    "2024-12-25", "2024-12-26", "2024-01-01", "2024-07-01", "2024-11-29",
    "2025-12-25", "2025-12-26", "2025-01-01", "2025-07-01", "2025-11-28",
}


def generate_series(store: str, category: str, dates: pd.DatetimeIndex) -> np.ndarray:
    n = len(dates)
    day_index = np.arange(n)

    base_level = {
        "Electronique": 180, "Epicerie": 320, "Vetements": 140, "Maison": 110,
    }[category]

    store_multiplier = {
        "Montreal-Centre": 1.4, "Laval": 1.0, "Quebec-City": 0.9, "Longueuil": 0.8,
    }[store]

    # Tendance de croissance légère sur 900 jours
    trend = base_level * (1 + 0.00025 * day_index)

    # Saisonnalité annuelle (pic en décembre pour Electronique/Vetements, stable pour Epicerie)
    annual_amp = {"Electronique": 0.55, "Vetements": 0.35, "Epicerie": 0.10, "Maison": 0.25}[category]
    day_of_year = dates.dayofyear.values
    annual_season = 1 + annual_amp * np.sin(2 * np.pi * (day_of_year - 80) / 365.25) ** 2 * \
        (day_of_year > 300).astype(float) * 1.8 + annual_amp * 0.3 * np.sin(2 * np.pi * day_of_year / 365.25)

    # Saisonnalité hebdomadaire (plus de ventes vendredi/samedi)
    weekday = dates.dayofweek.values  # 0=lundi ... 6=dimanche
    weekly_pattern = np.array([0.9, 0.9, 0.95, 1.0, 1.15, 1.35, 1.1])
    weekly_season = weekly_pattern[weekday]

    # Effet jour férié : gros pic juste avant Noël pour Electronique/Vetements, creux le jour même
    date_strs = dates.strftime("%Y-%m-%d")
    is_holiday = np.isin(date_strs, list(HOLIDAYS)).astype(float)
    holiday_effect = 1 - 0.6 * is_holiday  # magasins fermés/quasi fermés les jours fériés

    values = base_level * store_multiplier / base_level * trend * annual_season * weekly_season * holiday_effect

    # Bruit multiplicatif réaliste
    noise = RNG.normal(1.0, 0.08, size=n)
    values = values * noise

    return np.clip(values, 0, None)


def inject_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """Injecte volontairement quelques anomalies réelles dans les données,
    pour pouvoir tester la détection d'anomalies plus tard."""
    df = df.copy()

    # Anomalie 1 : rupture de stock Electronique à Montreal-Centre (chute brutale, 5 jours)
    mask = (
        (df["store"] == "Montreal-Centre") & (df["category"] == "Electronique") &
        (df["date"] >= "2024-06-10") & (df["date"] <= "2024-06-14")
    )
    df.loc[mask, "sales"] = df.loc[mask, "sales"] * 0.1

    # Anomalie 2 : promotion flash Vetements à Laval (pic x3, 3 jours)
    mask = (
        (df["store"] == "Laval") & (df["category"] == "Vetements") &
        (df["date"] >= "2024-11-01") & (df["date"] <= "2024-11-03")
    )
    df.loc[mask, "sales"] = df.loc[mask, "sales"] * 3.2

    # Anomalie 3 : incident système (perte de ventes) Epicerie Quebec-City (1 jour)
    mask = (
        (df["store"] == "Quebec-City") & (df["category"] == "Epicerie") &
        (df["date"] == "2025-02-20")
    )
    df.loc[mask, "sales"] = df.loc[mask, "sales"] * 0.05

    return df


def generate_dataset() -> pd.DataFrame:
    dates = pd.date_range(START_DATE, periods=N_DAYS, freq="D")

    rows = []
    for store in STORES:
        for category in CATEGORIES:
            values = generate_series(store, category, dates)
            for d, v in zip(dates, values):
                rows.append({
                    "date": d,
                    "store": store,
                    "category": category,
                    "sales": round(float(v), 2),
                })

    df = pd.DataFrame(rows)
    df = inject_anomalies(df)
    df["sales"] = df["sales"].round(2)
    return df


if __name__ == "__main__":
    df = generate_dataset()
    out_path = Path(__file__).parent / "sales.csv"
    df.to_csv(out_path, index=False)
    print(f"Dataset généré : {out_path}")
    print(f"Lignes : {len(df):,}")
    print(f"Période : {df['date'].min().date()} -> {df['date'].max().date()}")
    print(df.head())
