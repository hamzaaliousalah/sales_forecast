"""
export_for_bi.py
==================
Prépare une couche de données PROPRE et STABLE, conçue spécifiquement pour
être branchée à Power BI ou Tableau.

Pourquoi un export séparé plutôt que de connecter directement le CSV brut ?
En entreprise, on ne connecte JAMAIS un outil BI directement aux données
brutes -> on construit une "couche sémantique" (ici une base SQLite, mais
en entreprise ce serait un data warehouse comme Snowflake/BigQuery) qui
contient déjà les données nettoyées, jointes, et prêtes à visualiser. Ça
évite que chaque utilisateur BI refasse sa propre logique de calcul.

Ce script produit :
- Une base SQLite `sales_analytics.db` avec 2 tables :
  - `sales_history` : ventes réelles + prévisions + anomalies, ligne par jour
  - `summary_by_category` : agrégats mensuels prêts pour un TCD Power BI
- Un CSV équivalent (au cas où tu préfères connecter un CSV directement)
"""

import sqlite3
from pathlib import Path

import pandas as pd

from anomaly import detect_anomalies

ROOT = Path(__file__).parent.parent
OUT_DB = ROOT / "models" / "sales_analytics.db"
OUT_CSV = ROOT / "models" / "sales_for_bi.csv"


def build_bi_export():
    df = detect_anomalies()

    # On reconstruit les colonnes store/category lisibles à partir du one-hot
    # (pour que Power BI/Tableau affichent "Montreal-Centre" et pas "store_Montreal-Centre")
    store_cols = [c for c in df.columns if c.startswith("store_")]
    cat_cols = [c for c in df.columns if c.startswith("cat_")]

    df["store"] = df[store_cols].idxmax(axis=1).str.replace("store_", "", regex=False)
    df["category"] = df[cat_cols].idxmax(axis=1).str.replace("cat_", "", regex=False)

    bi_table = df[[
        "date", "store", "category", "sales", "predicted_sales",
        "residual", "z_score", "is_anomaly", "anomaly_direction",
    ]].copy()

    bi_table["date"] = bi_table["date"].dt.strftime("%Y-%m-%d")
    bi_table["forecast_error_pct"] = (
        (bi_table["sales"] - bi_table["predicted_sales"]).abs() / bi_table["sales"].clip(lower=1)
    ) * 100
    bi_table["forecast_error_pct"] = bi_table["forecast_error_pct"].round(2)

    # Agrégat mensuel, prêt pour un TCD ou un graphique de tendance dans Power BI
    monthly = bi_table.copy()
    monthly["month"] = pd.to_datetime(monthly["date"]).dt.to_period("M").astype(str)
    summary = (
        monthly.groupby(["month", "store", "category"])
        .agg(
            total_sales=("sales", "sum"),
            total_predicted=("predicted_sales", "sum"),
            avg_forecast_error_pct=("forecast_error_pct", "mean"),
            n_anomalies=("is_anomaly", "sum"),
        )
        .reset_index()
    )
    summary["total_sales"] = summary["total_sales"].round(2)
    summary["total_predicted"] = summary["total_predicted"].round(2)
    summary["avg_forecast_error_pct"] = summary["avg_forecast_error_pct"].round(2)

    # --- Export SQLite (recommandé pour Power BI/Tableau : connexion ODBC/native) ---
    conn = sqlite3.connect(OUT_DB)
    bi_table.to_sql("sales_history", conn, if_exists="replace", index=False)
    summary.to_sql("summary_by_category", conn, if_exists="replace", index=False)
    conn.close()

    # --- Export CSV (alternative simple) ---
    bi_table.to_csv(OUT_CSV, index=False)

    print(f"Export SQLite créé : {OUT_DB}")
    print(f"Export CSV créé    : {OUT_CSV}")
    print(f"\nTable 'sales_history'      : {len(bi_table):,} lignes")
    print(f"Table 'summary_by_category': {len(summary):,} lignes")

    return bi_table, summary


if __name__ == "__main__":
    build_bi_export()
