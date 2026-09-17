"""
anomaly.py
==========
Détecte les anomalies dans les ventes réelles en comparant chaque valeur
réelle à ce que le modèle de prévision attendait.

Principe : si l'écart entre le réel et la prévision est beaucoup plus
grand que d'habitude (mesuré en nombre d'écarts-types, un "z-score"), on
signale une anomalie. C'est une technique standard de "residual-based
anomaly detection" utilisée en supply chain et en finance.

En entreprise, ce module déclencherait une vraie alerte (email, Slack,
Teams). Ici on simule l'alerte en l'affichant / en la loggant, avec le code
prêt à brancher sur un vrai webhook.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from features import build_features, get_feature_columns

ROOT = Path(__file__).parent.parent
DATA_PATH = ROOT / "data" / "sales.csv"
MODEL_DIR = ROOT / "models"

Z_SCORE_THRESHOLD = 2.5  # au-delà de 2.5 écarts-types -> anomalie


def detect_anomalies() -> pd.DataFrame:
    model = joblib.load(MODEL_DIR / "forecast_model.pkl")
    feature_cols = joblib.load(MODEL_DIR / "feature_cols.pkl")

    raw = pd.read_csv(DATA_PATH, parse_dates=["date"])
    feat_df = build_features(raw)
    model_df = feat_df.dropna(subset=feature_cols).reset_index(drop=True)

    X = model_df[feature_cols]
    model_df["predicted_sales"] = np.clip(model.predict(X), 0, None)
    model_df["residual"] = model_df["sales"] - model_df["predicted_sales"]

    # Le "residual_std" est calculé PAR magasin+catégorie car chaque série
    # a une variabilité naturelle différente
    store_cols = [c for c in model_df.columns if c.startswith("store_")]
    cat_cols = [c for c in model_df.columns if c.startswith("cat_")]

    model_df["series_key"] = (
        model_df[store_cols].astype(int).astype(str).agg("".join, axis=1) + "_" +
        model_df[cat_cols].astype(int).astype(str).agg("".join, axis=1)
    )

    residual_std = model_df.groupby("series_key")["residual"].transform("std")
    model_df["z_score"] = model_df["residual"] / residual_std.replace(0, np.nan)

    model_df["is_anomaly"] = model_df["z_score"].abs() > Z_SCORE_THRESHOLD
    model_df["anomaly_direction"] = np.select(
        [model_df["z_score"] > Z_SCORE_THRESHOLD, model_df["z_score"] < -Z_SCORE_THRESHOLD],
        ["spike_above_expected", "drop_below_expected"],
        default="normal",
    )

    return model_df


def send_alert(anomaly_row: pd.Series):
    """
    Simule l'envoi d'une alerte. En production, remplace le print()
    par un vrai appel webhook Slack/Teams ou un envoi d'email.

    Exemple d'intégration Slack réelle (à décommenter et configurer) :

        import requests
        requests.post(SLACK_WEBHOOK_URL, json={
            "text": f"🚨 Anomalie détectée : {anomaly_row['date']} ..."
        })
    """
    print(
        f"🚨 ALERTE — {anomaly_row['date'].date()} | "
        f"série: {anomaly_row['series_key']} | "
        f"type: {anomaly_row['anomaly_direction']} | "
        f"réel={anomaly_row['sales']:.1f} vs prévu={anomaly_row['predicted_sales']:.1f} "
        f"(z-score={anomaly_row['z_score']:.2f})"
    )


if __name__ == "__main__":
    df = detect_anomalies()
    anomalies = df[df["is_anomaly"]].sort_values("date")

    # On sauvegarde AVANT d'afficher les alertes : si la sortie console est
    # coupée (pipe fermé, terminal interrompu), le fichier de résultats doit
    # quand même exister pour les étapes suivantes du pipeline.
    anomalies[["date", "series_key", "sales", "predicted_sales", "z_score", "anomaly_direction"]].to_csv(
        MODEL_DIR / "detected_anomalies.csv", index=False
    )

    print(f"Nombre total d'observations analysées : {len(df):,}")
    print(f"Anomalies détectées : {len(anomalies)}")
    print(f"Résultats sauvegardés : {MODEL_DIR / 'detected_anomalies.csv'}\n")

    for _, row in anomalies.iterrows():
        send_alert(row)
