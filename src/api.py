"""
api.py
======
Expose le système de prévision via une API REST.

Endpoints :
- GET  /health                          -> vérifie que l'API tourne
- GET  /forecast/{store}/{category}     -> prévision des N prochains jours
- GET  /anomalies                       -> dernières anomalies détectées
- GET  /metrics                         -> métriques du modèle actuellement en prod
- POST /retrain                          -> relance l'entraînement (async, simulé ici)

Lance avec : uvicorn api:app --reload --port 8001
Documentation interactive : http://localhost:8001/docs
"""

import json
import subprocess
import sys
from pathlib import Path
from contextlib import asynccontextmanager

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException

from features import build_features, get_feature_columns

ROOT = Path(__file__).parent.parent
MODEL_DIR = ROOT / "models"
DATA_PATH = ROOT / "data" / "sales.csv"

artifacts = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    artifacts["model"] = joblib.load(MODEL_DIR / "forecast_model.pkl")
    artifacts["feature_cols"] = joblib.load(MODEL_DIR / "feature_cols.pkl")
    artifacts["raw"] = pd.read_csv(DATA_PATH, parse_dates=["date"])
    print("Modèle de prévision chargé.")
    yield
    artifacts.clear()


app = FastAPI(
    title="Sales Forecasting API",
    description="API de prévision des ventes et de détection d'anomalies",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in artifacts}


@app.get("/metrics")
def metrics():
    path = MODEL_DIR / "metrics.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Aucune métrique disponible. Entraîne d'abord le modèle.")
    with open(path) as f:
        return json.load(f)


@app.get("/forecast/{store}/{category}")
def forecast(store: str, category: str, horizon_days: int = 14):
    """
    Génère une prévision itérative pour les `horizon_days` prochains jours.

    Technique : prévision "récursive" -> on prédit le jour 1, on ajoute
    cette prédiction à l'historique, on recalcule les lags, on prédit le
    jour 2, etc. C'est la méthode standard pour un modèle ML de forecasting
    multi-step (contrairement à un modèle statistique comme Prophet qui
    prédit nativement plusieurs jours d'un coup).
    """
    if horizon_days < 1 or horizon_days > 90:
        raise HTTPException(status_code=400, detail="horizon_days doit être entre 1 et 90")

    raw = artifacts["raw"]
    subset = raw[(raw["store"] == store) & (raw["category"] == category)].copy()
    if subset.empty:
        raise HTTPException(status_code=404, detail=f"Aucune donnée pour store='{store}' category='{category}'")

    model = artifacts["model"]
    feature_cols = artifacts["feature_cols"]

    history = subset.sort_values("date").reset_index(drop=True)
    last_date = history["date"].max()

    predictions = []
    working_history = history.copy()

    for step in range(1, horizon_days + 1):
        next_date = last_date + pd.Timedelta(days=step)
        new_row = pd.DataFrame([{
            "date": next_date, "store": store, "category": category, "sales": np.nan,
        }])
        temp = pd.concat([working_history, new_row], ignore_index=True)
        feat = build_features(temp)

        for col in feature_cols:
            if col not in feat.columns:
                feat[col] = 0

        last_row = feat.iloc[[-1]][feature_cols]
        pred = float(np.clip(model.predict(last_row)[0], 0, None))

        predictions.append({"date": next_date.strftime("%Y-%m-%d"), "predicted_sales": round(pred, 2)})

        # On ajoute la prédiction à l'historique de travail pour que les
        # lags du jour suivant puissent s'en servir
        new_row["sales"] = pred
        working_history = pd.concat([working_history, new_row], ignore_index=True)

    return {
        "store": store,
        "category": category,
        "horizon_days": horizon_days,
        "last_actual_date": last_date.strftime("%Y-%m-%d"),
        "forecast": predictions,
    }


@app.get("/anomalies")
def anomalies(limit: int = 20):
    path = MODEL_DIR / "detected_anomalies.csv"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Aucune anomalie calculée. Lance src/anomaly.py d'abord.")
    df = pd.read_csv(path)
    df = df.sort_values("date", ascending=False).head(limit)
    return df.to_dict(orient="records")


@app.post("/retrain")
def retrain():
    """
    Relance le pipeline complet (features + entraînement + détection
    d'anomalies + export BI) en tant que sous-processus.

    En production réelle, ceci serait plutôt déclenché par un scheduler
    (cron, Airflow, GitHub Actions programmé) plutôt que par un appel API
    direct -- exposé ici pour la démo et pour pouvoir le tester facilement.
    """
    try:
        subprocess.run([sys.executable, "train_forecast.py"], check=True, cwd=str(Path(__file__).parent))
        subprocess.run([sys.executable, "anomaly.py"], check=True, cwd=str(Path(__file__).parent))
        subprocess.run([sys.executable, "export_for_bi.py"], check=True, cwd=str(Path(__file__).parent))
    except subprocess.CalledProcessError as e:
        raise HTTPException(status_code=500, detail=f"Échec du réentraînement : {e}")

    # Recharger le nouveau modèle en mémoire
    artifacts["model"] = joblib.load(MODEL_DIR / "forecast_model.pkl")
    artifacts["feature_cols"] = joblib.load(MODEL_DIR / "feature_cols.pkl")

    with open(MODEL_DIR / "metrics.json") as f:
        new_metrics = json.load(f)

    return {"status": "retrained", "new_metrics": new_metrics}
