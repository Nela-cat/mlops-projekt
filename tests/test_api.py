import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api import LICZBA_CECH, InformacjeOModelu, app


class ModelZastepczy:
    """Prosty obiekt zastepczy modelu do niezaleznych testow API."""

    def __init__(self):
        self.liczba_wywolan_predict = 0
        self.ostatni_ksztalt = None

    def predict(self, X):
        self.liczba_wywolan_predict += 1
        self.ostatni_ksztalt = X.shape
        return np.array([indeks % 2 for indeks in range(X.shape[0])])

    def predict_proba(self, X):
        wiersze = [
            [0.85, 0.15] if indeks % 2 == 0 else [0.2, 0.8]
            for indeks in range(X.shape[0])
        ]
        return np.array(wiersze, dtype=float)


@pytest.fixture
def klient_i_model():
    # Testy nie uruchamiaja lifespan (brak "with TestClient(app)"),
    # tylko podstawiaja do app.state obiekt zastepczy modelu i metadanych.
    # Dzieki temu testy sa niezalezne od zewnetrznych uslug (Docker i MLflow).
    model = ModelZastepczy()
    app.state.model = model
    app.state.model_info = InformacjeOModelu(
        nazwa="breast_cancer",
        wersja="1",
        alias="champion",
        metryki={"accuracy": 0.95},
    )
    klient = TestClient(app)
    yield klient, model
    app.state.model = None
    app.state.model_info = None


def test_health(klient_i_model):
    klient, _ = klient_i_model
    odpowiedz = klient.get("/health")
    assert odpowiedz.status_code == 200
    assert odpowiedz.json() == {"status": "ok", "model_zaladowany": True}


def test_model_info(klient_i_model):
    klient, _ = klient_i_model
    odpowiedz = klient.get("/model-info")
    assert odpowiedz.status_code == 200
    dane = odpowiedz.json()
    assert dane["nazwa"] == "breast_cancer"
    assert dane["wersja"] == "1"
    assert dane["alias"] == "champion"
    assert "accuracy" in dane["metryki"]


def test_predict_poprawne_dane(klient_i_model):
    klient, model = klient_i_model
    odpowiedz = klient.post("/predict", json={"cechy": [1.0] * LICZBA_CECH})
    assert odpowiedz.status_code == 200
    dane = odpowiedz.json()
    assert dane["klasa"] == 0
    assert dane["prawdopodobienstwo"] == 0.85
    assert model.ostatni_ksztalt == (1, LICZBA_CECH)


def test_predict_niepoprawne_dane_422(klient_i_model):
    klient, _ = klient_i_model
    odpowiedz = klient.post("/predict", json={"cechy": [1.0, 2.0, 3.0]})
    assert odpowiedz.status_code == 422


def test_predict_batch(klient_i_model):
    klient, model = klient_i_model
    obserwacje = [[1.0] * LICZBA_CECH, [2.0] * LICZBA_CECH, [3.0] * LICZBA_CECH]
    odpowiedz = klient.post("/predict-batch", json={"obserwacje": obserwacje})
    assert odpowiedz.status_code == 200
    dane = odpowiedz.json()
    assert len(dane["predykcje"]) == 3
    assert dane["predykcje"][0] == {"klasa": 0, "prawdopodobienstwo": 0.85}
    assert dane["predykcje"][1] == {"klasa": 1, "prawdopodobienstwo": 0.8}
    assert model.liczba_wywolan_predict == 1
    assert model.ostatni_ksztalt == (3, LICZBA_CECH)


def test_predict_batch_niepoprawne_dane_422(klient_i_model):
    klient, _ = klient_i_model
    odpowiedz = klient.post("/predict-batch", json={"obserwacje": [[1.0, 2.0]]})
    assert odpowiedz.status_code == 422
