"""
train_forecast.py
==================
Entraîne un modèle XGBoost de prévision des ventes quotidiennes, par
magasin et par catégorie, en utilisant les features temporelles.

Évaluation : on split par DATE (pas aléatoirement !) -> on entraîne sur le
passé, on teste sur les 60 derniers jours. C'est la SEULE façon correcte
d'évaluer un modèle de série temporelle : un split aléatoire donnerait des
résultats artificiellement bons car le modèle "verrait" des morceaux du
futur pendant l'entraînement (fuite de données temporelle).

Métriques utilisées :
- MAE (Mean Absolute Error) : erreur moyenne en unités réelles (ex: "on se
  trompe en moyenne de 12 unités de ventes par jour")
- MAPE (Mean Absolute Percentage Error) : erreur moyenne en %, plus facile
  à communiquer à des gens non techniques ("le modèle se trompe de 8% en moyenne")
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from features import build_features, get_feature_columns

ROOT = Path(__file__).parent.parent
DATA_PATH = ROOT / "data" / "sales.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

TEST_DAYS = 60


def mean_absolute_percentage_error(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true > 1e-6
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def train_model():
    raw = pd.read_csv(DATA_PATH, parse_dates=["date"])
    feat_df = build_features(raw)

    feature_cols = get_feature_columns(feat_df)

    # On enlève les lignes où les lags ne sont pas encore disponibles
    # (les 28 premiers jours de chaque série, nécessaires pour calculer lag_28)
    model_df = feat_df.dropna(subset=feature_cols).reset_index(drop=True)

    split_date = model_df["date"].max() - pd.Timedelta(days=TEST_DAYS)
    train_df = model_df[model_df["date"] <= split_date]
    test_df = model_df[model_df["date"] > split_date]

    X_train, y_train = train_df[feature_cols], train_df["sales"]
    X_test, y_test = test_df[feature_cols], test_df["sales"]

    params = dict(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.03,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=42,
    )

    model = XGBRegressor(**params)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_pred = np.clip(y_pred, 0, None)  # les ventes ne peuvent pas être négatives

    mae = float(np.mean(np.abs(y_test.values - y_pred)))
    mape = mean_absolute_percentage_error(y_test.values, y_pred)
    rmse = float(np.sqrt(np.mean((y_test.values - y_pred) ** 2)))

    # Comparaison avec une baseline naïve : "les ventes de demain = les
    # ventes d'il y a 7 jours" -> un modèle sérieux doit battre ça
    naive_pred = test_df["lag_7"].values
    naive_mae = float(np.mean(np.abs(y_test.values - naive_pred)))
    naive_mape = mean_absolute_percentage_error(y_test.values, naive_pred)

    metrics = {
        "mae": round(mae, 2),
        "mape_pct": round(mape, 2),
        "rmse": round(rmse, 2),
        "naive_baseline_mae": round(naive_mae, 2),
        "naive_baseline_mape_pct": round(naive_mape, 2),
        "improvement_vs_naive_pct": round((1 - mae / naive_mae) * 100, 1),
    }

    joblib.dump(model, MODEL_DIR / "forecast_model.pkl")
    joblib.dump(feature_cols, MODEL_DIR / "feature_cols.pkl")

    with open(MODEL_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Feature importance : utile pour expliquer le modèle en entrevue
    importances = dict(zip(feature_cols, model.feature_importances_.round(4).tolist()))
    top_features = dict(sorted(importances.items(), key=lambda x: -x[1])[:10])
    with open(MODEL_DIR / "feature_importance.json", "w") as f:
        json.dump(top_features, f, indent=2)

    print("=== Résultats de l'entraînement ===")
    print(json.dumps(metrics, indent=2))
    print("\nTop 10 features les plus importantes :")
    for k, v in top_features.items():
        print(f"  {k}: {v}")

    return model, metrics, feat_df, feature_cols


if __name__ == "__main__":
    train_model()
