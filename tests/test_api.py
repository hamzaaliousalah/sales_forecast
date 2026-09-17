"""
test_api.py
===========
Tests automatisés de l'API de prévision des ventes.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pytest
from fastapi.testclient import TestClient
from api import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_metrics_available(client):
    response = client.get("/metrics")
    assert response.status_code == 200
    body = response.json()
    assert "mape_pct" in body
    assert body["mape_pct"] < 30  # garde-fou : le modèle ne doit pas être absurdement mauvais


def test_forecast_valid_store_category(client):
    response = client.get("/forecast/Montreal-Centre/Electronique?horizon_days=7")
    assert response.status_code == 200
    body = response.json()
    assert len(body["forecast"]) == 7
    for day in body["forecast"]:
        assert day["predicted_sales"] >= 0  # les ventes ne peuvent jamais être négatives


def test_forecast_unknown_store_returns_404(client):
    response = client.get("/forecast/Ville-Inexistante/Electronique?horizon_days=7")
    assert response.status_code == 404


def test_forecast_horizon_out_of_bounds(client):
    response = client.get("/forecast/Montreal-Centre/Electronique?horizon_days=999")
    assert response.status_code == 400


def test_anomalies_endpoint_returns_list(client):
    response = client.get("/anomalies?limit=5")
    assert response.status_code == 200
    body = response.json()
    assert isinstance(body, list)
    assert len(body) <= 5
