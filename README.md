# Sales Forecasting & Anomaly Detection — MLOps Pipeline

Système complet de prévision des ventes multi-magasins avec XGBoost,
détection d'anomalies basée sur les résidus, export prêt pour Power BI /
Tableau, API FastAPI, dashboard web, tests automatisés et pipeline CI/CD
avec réentraînement programmé.

---

## Structure du projet

```
sales_forecast/
├── data/
│   ├── generate_sales_data.py   # génère l'historique de ventes synthétique
│   └── sales.csv                 # (généré)
├── src/
│   ├── features.py                # feature engineering temporel (lags, rolling)
│   ├── train_forecast.py          # entraînement XGBoost + évaluation
│   ├── anomaly.py                  # détection d'anomalies (résidus + z-score)
│   ├── export_for_bi.py            # export SQLite/CSV pour Power BI / Tableau
│   ├── export_dashboard_json.py    # export JSON pour le dashboard web
│   └── api.py                       # API FastAPI
├── models/                         # modèle entraîné + exports (générés)
├── dashboard/
│   ├── index.html                  # dashboard web autonome (Chart.js)
│   └── data.json                   # données pour le dashboard (généré)
├── tests/
│   └── test_api.py
├── .github/workflows/ci.yml        # CI/CD + réentraînement programmé
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## Installation

```bash
cd sales_forecast
python3 -m venv venv
source venv/bin/activate        # Windows : venv\Scripts\activate
pip install -r requirements.txt
```

---

## Utilisation pas à pas

### A — Générer les données
```bash
python data/generate_sales_data.py
```
Crée `data/sales.csv` : 4 magasins × 4 catégories × 900 jours, avec
tendance, saisonnalité, jours fériés, et 3 anomalies volontairement injectées.

### B — Entraîner le modèle de prévision
```bash
cd src
python train_forecast.py
```
Affiche les métriques (MAE, MAPE, comparaison avec une baseline naïve) et
sauvegarde le modèle dans `models/forecast_model.pkl`.

**Résultat attendu** : le modèle doit battre la baseline naïve
("les ventes de demain = les ventes d'il y a 7 jours") d'environ 20-25%.
C'est la première chose à dire en entretien : un modèle qui ne bat pas une
baseline simple n'a aucune valeur ajoutée.

### C — Détecter les anomalies
```bash
python anomaly.py
```
Compare chaque vente réelle à ce que le modèle attendait, et signale les
écarts significatifs (z-score > 2.5). Les 3 anomalies injectées dans les
données (rupture de stock, promo flash, incident système) doivent
apparaître avec les z-scores les plus extrêmes de tout le dataset — c'est
la preuve que le système fonctionne vraiment.

### D — Exporter pour Power BI / Tableau
```bash
python export_for_bi.py
```
Crée `models/sales_analytics.db` (SQLite) et `models/sales_for_bi.csv`.

#### Connecter Power BI :
1. Ouvre Power BI Desktop
2. **Obtenir les données** → **Plus...** → cherche "ODBC" ou utilise le
   connecteur SQLite (si non installé : Fichier → Options → Add-ins, ou
   installe le pilote SQLite ODBC gratuit)
3. Alternative plus simple : **Obtenir les données** → **Texte/CSV** →
   sélectionne `models/sales_for_bi.csv`
4. Une fois importé, crée :
   - Un graphique en courbes : `date` (axe X) vs `sales` et `predicted_sales`
     (axe Y), avec un filtre sur `store` et `category`
   - Une carte visuelle avec `n_anomalies` en grand chiffre
   - Un tableau croisé dynamique utilisant `summary_by_category`

#### Connecter Tableau :
1. Ouvre Tableau Desktop/Public
2. **Se connecter à des données** → **Fichier texte** → sélectionne le CSV
   (ou **Autres bases de données (ODBC)** pour SQLite)
3. Glisse `date` sur les colonnes, `sales` et `predicted_sales` sur les
   lignes pour un graphique de comparaison réel/prévu
4. Filtre interactif sur `store` et `category` (glisse-les dans "Filtres")

### E — Lancer l'API
```bash
uvicorn api:app --reload --port 8000
```
Documentation interactive : **http://localhost:8000/docs**

Exemples d'appels :
```bash
# Prévision des 14 prochains jours
curl "http://localhost:8000/forecast/Montreal-Centre/Electronique?horizon_days=14"

# Dernières anomalies détectées
curl "http://localhost:8000/anomalies?limit=10"

# Métriques du modèle en prod
curl "http://localhost:8000/metrics"

# Déclencher un réentraînement complet
curl -X POST "http://localhost:8000/retrain"
```

### F — Voir le dashboard web
```bash
# depuis src/ : génère les données du dashboard
python export_dashboard_json.py

# puis sers le dashboard
cd ../dashboard
python3 -m http.server 8080
```
Ouvre **http://localhost:8080** — dashboard interactif avec sélection de
magasin/catégorie, courbe réel vs prévu, et points rouges sur les anomalies.

---

