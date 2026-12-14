"""API prognozy popytu na rowery (FastAPI): /predict, /health, /model/info.

Uruchomienie lokalne: `uvicorn api.app:app --reload` (dokumentacja interaktywna: http://127.0.0.1:8000/docs).
Wejście jest walidowane (Pydantic): zakresy liczb, długość historii, pełna godzina, czas lokalny bez strefy.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, field_validator

from src.config import load_config
from src.predict import (
    MAX_HISTORY_HOURS,
    MIN_HISTORY_HOURS,
    MIN_WEATHER_HOURS,
    Artifacts,
    InvalidRequest,
    UnknownStation,
    load_artifacts,
    predict_one,
)

Count = Annotated[int, Field(ge=0, le=500)]


class WeatherHour(BaseModel):
    temperature_2m: float = Field(ge=-60, le=60, description="Temperatura w stopniach Celsjusza")
    precipitation: float = Field(ge=0, le=300, description="Opad w mm")
    wind_speed_10m: float = Field(ge=0, le=300, description="Prędkość wiatru w km/h")


class PredictRequest(BaseModel):
    station_id: str = Field(min_length=1, max_length=20, examples=["6140.05"])
    target_hour: datetime = Field(description="Prognozowana godzina, czas lokalny Nowego Jorku, bez strefy czasowej")
    recent_departures: list[Count | None] = Field(
        min_length=MIN_HISTORY_HOURS,
        max_length=MAX_HISTORY_HOURS,
        description="Odjazdy ze stacji w kolejnych godzinach; ostatni element = godzina tuż przed target_hour (brak danych = null)",
    )
    recent_weather: list[WeatherHour] = Field(
        min_length=MIN_WEATHER_HOURS,
        max_length=MAX_HISTORY_HOURS,
        description="Pogoda z kolejnych godzin; ostatni element = godzina tuż przed target_hour",
    )

    @field_validator("target_hour")
    @classmethod
    def local_whole_hour(cls, v: datetime) -> datetime:
        if v.tzinfo is not None:
            raise ValueError("podaj czas lokalny Nowego Jorku bez strefy czasowej, np. 2025-08-12T17:00:00")
        if v.minute or v.second or v.microsecond:
            raise ValueError("target_hour musi być pełną godziną")
        return v


class PredictResponse(BaseModel):
    station_id: str
    target_hour: datetime
    forecast_mean: float = Field(description="Prognoza średniej liczby odjazdów w godzinie")
    forecast_quantile: float = Field(description="Prognoza kwantylowa: popyt nie przekroczy tej wartości w ok. q godzin")
    quantile: float
    missing_features: list[str] = Field(description="Cechy bez wartości (np. za krótka historia); model obsługuje braki")


def create_app(artifacts: Artifacts | None = None) -> FastAPI:
    """Fabryka aplikacji. Bez argumentu modele ładują się przy starcie z katalogu models/ (ustawienia z config.yaml)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.artifacts = artifacts if artifacts is not None else load_artifacts(load_config())
        yield

    app = FastAPI(
        title="Prognoza popytu na rowery miejskie",
        description="Prognoza liczby odjazdów ze stacji w następnej godzinie (średnia i kwantyl 0,75).",
        version="1.0.0",
        lifespan=lifespan,
    )

    def art(request: Request) -> Artifacts:
        return request.app.state.artifacts

    @app.get("/health")
    def health(request: Request) -> dict:
        return {"status": "ok", "model_loaded": hasattr(request.app.state, "artifacts")}

    @app.get("/model/info")
    def model_info(request: Request) -> dict:
        a = art(request)
        meta = a.meta
        return {
            "model": meta["model"],
            "decision_model": meta["decision_model"],
            "quantile": meta["quantile"],
            "costs": meta["costs"],
            "trained_on": meta["trained_on"],
            "training_rows": meta["training_rows"],
            "training_hour_min": meta["training_hour_min"],
            "training_hour_max": meta["training_hour_max"],
            "n_features": len(meta["feature_names"]),
            "hyperparameters": meta["hyperparameters"],
            "validation_before_refit": meta.get("validation_before_refit"),
            "model_size_mb": meta["model_size_mb"],
            "packages": meta["packages"],
            "created_utc": meta["created_utc"],
            "known_stations": len(a.stations),
        }

    @app.post("/predict", response_model=PredictResponse)
    def predict(payload: PredictRequest, request: Request) -> PredictResponse:
        try:
            result = predict_one(
                art(request),
                payload.station_id,
                payload.target_hour,
                payload.recent_departures,
                [w.model_dump() for w in payload.recent_weather],
            )
        except UnknownStation as exc:
            raise HTTPException(status_code=404, detail=f"Nieznana stacja: {payload.station_id}. Model zna {len(art(request).stations)} stacji.") from exc
        except InvalidRequest as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return PredictResponse(station_id=payload.station_id, target_hour=payload.target_hour, **result)

    return app


app = create_app()