"""
export_dashboard_json.py
==========================
Génère dashboard/data.json à partir de l'export BI, pour alimenter le
dashboard web statique (dashboard/index.html).

On garde seulement les 180 derniers jours par série pour que le fichier
JSON reste léger (un dashboard statique n'a pas besoin de tout
l'historique pour être utile visuellement).
"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
BI_CSV = ROOT / "models" / "sales_for_bi.csv"
OUT_PATH = ROOT / "dashboard" / "data.json"


def export_dashboard_data(n_days: int = 180):
    df = pd.read_csv(BI_CSV, parse_dates=["date"])

    export = {}
    for (store, category), group in df.groupby(["store", "category"]):
        group = group.sort_values("date").tail(n_days)
        export.setdefault(store, {})[category] = {
            "dates": group["date"].dt.strftime("%Y-%m-%d").tolist(),
            "sales": group["sales"].round(1).tolist(),
            "predicted": group["predicted_sales"].round(1).tolist(),
            "is_anomaly": group["is_anomaly"].astype(bool).tolist(),
        }

    with open(OUT_PATH, "w") as f:
        json.dump(export, f)

    print(f"Dashboard data généré : {OUT_PATH}")
    print(f"Magasins : {list(export.keys())}")


if __name__ == "__main__":
    export_dashboard_data()
