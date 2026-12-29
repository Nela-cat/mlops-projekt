import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import mlflow.sklearn
import numpy as np
import yaml
from fastapi import FastAPI, HTTPException
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, Field

# Sciezka do pliku konfiguracyjnego w katalogu glownym projektu
SCIEZKA_KONFIGURACJI = Path(__file__).resolve().parent.parent / "config.yaml"

with open(SCIEZKA_KONFIGURACJI, encoding="utf-8") as plik:
    KONFIGURACJA = yaml.safe_load(plik)

# Zmienna srodowiskowa ma pierwszenstwo przed wartoscia z pliku
MLFLOW_URI = os.getenv("MLFLOW_URI", KONFIGURACJA["mlflow"]["tracking_uri"])
NAZWA_MODELU = KONFIGURACJA["model"]["nazwa"]
ALIAS_MODELU = KONFIGURACJA["model"]["alias"]
LICZBA_CECH = KONFIGURACJA["model"]["liczba_cech"]

WektorCech = Annotated[
    list[float],
    Field(min_length=LICZBA_CECH, max_length=LICZBA_CECH),
]


class ZadaniePredykcji(BaseModel):
    cechy: list[float] = Field(
        ...,
        min_length=LICZBA_CECH,
        max_length=LICZBA_CECH,
        description="Wektor cech pojedynczej obserwacji",
    )


class OdpowiedzPredykcji(BaseModel):
    klasa: int = Field(description="Przewidziana etykieta klasy")
    prawdopodobienstwo: float = Field(
        ge=0.0,
        le=1.0,
        description="Prawdopodobienstwo przewidzianej klasy",
    )


class ZadaniePredykcjiWsadowej(BaseModel):
    obserwacje: list[WektorCech] = Field(
        ...,
        min_length=1,
        description="Lista wektorow cech do jednoczesnej predykcji",
    )


class OdpowiedzPredykcjiWsadowej(BaseModel):
    predykcje: list[OdpowiedzPredykcji] = Field(
        description="Lista predykcji odpowiadajaca kolejnosci obserwacji",
    )


class InformacjeOModelu(BaseModel):
    nazwa: str = Field(description="Nazwa modelu w rejestrze MLflow")
    wersja: str = Field(description="Numer wersji wskazywanej przez alias")
    alias: str = Field(description="Alias wskazujacy serwowana wersje")
    metryki: dict[str, float] = Field(
        description="Metryki jakosci zapisane w uruchomieniu modelu",
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Ladowanie modelu oraz jego metadanych przy starcie aplikacji."""
    mlflow.set_tracking_uri(MLFLOW_URI)
    klient = MlflowClient(tracking_uri=MLFLOW_URI)
    wersja_modelu = klient.get_model_version_by_alias(NAZWA_MODELU, ALIAS_MODELU)
    uruchomienie = klient.get_run(wersja_modelu.run_id)
    app.state.model = mlflow.sklearn.load_model(
        f"models:/{NAZWA_MODELU}/{wersja_modelu.version}"
    )
    app.state.model_info = InformacjeOModelu(
        nazwa=NAZWA_MODELU,
        wersja=str(wersja_modelu.version),
        alias=ALIAS_MODELU,
        metryki=uruchomienie.data.metrics,
    )
    yield
    app.state.model = None
    app.state.model_info = None


app = FastAPI(
    title="API projektu semestralnego",
    description="Serwowanie modelu klasyfikacyjnego z rejestru MLflow",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    model_zaladowany = getattr(app.state, "model", None) is not None
    return {"status": "ok", "model_zaladowany": model_zaladowany}


@app.get("/model-info", response_model=InformacjeOModelu)
def model_info():
    info = getattr(app.state, "model_info", None)
    if info is None:
        raise HTTPException(
            status_code=503,
            detail="Informacje o modelu nie sa zaladowane",
        )
    return info


@app.post("/predict", response_model=OdpowiedzPredykcji)
def predict(zadanie: ZadaniePredykcji):
    obserwacja = np.array(zadanie.cechy, dtype=float).reshape(1, -1)
    klasa = int(app.state.model.predict(obserwacja)[0])
    prawdopodobienstwa = app.state.model.predict_proba(obserwacja)[0]
    return OdpowiedzPredykcji(
        klasa=klasa,
        prawdopodobienstwo=float(prawdopodobienstwa[klasa]),
    )


@app.post("/predict-batch", response_model=OdpowiedzPredykcjiWsadowej)
def predict_batch(zadanie: ZadaniePredykcjiWsadowej):
    macierz = np.array(zadanie.obserwacje, dtype=float)
    klasy = app.state.model.predict(macierz)
    prawdopodobienstwa = app.state.model.predict_proba(macierz)
    predykcje = [
        OdpowiedzPredykcji(
            klasa=int(klasa),
            prawdopodobienstwo=float(prawdopodobienstwa[indeks, int(klasa)]),
        )
        for indeks, klasa in enumerate(klasy)
    ]
    return OdpowiedzPredykcjiWsadowej(predykcje=predykcje)


# test cache warstw
