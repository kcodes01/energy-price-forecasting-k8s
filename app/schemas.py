"""Pydantic schemas for request/response bodies."""

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class PredictionFeatures(BaseModel):
    """Input features for a single price prediction.

    All fields are optional — if omitted, the API pulls the latest known
    values for that feature from ClickHouse instead of requiring the caller
    to supply them.
    """

    residual_load_mwh: Optional[float] = Field(
        None, description="Power consumption: residual load (MWh)"
    )
    renewable_pct: Optional[float] = Field(
        None, description="Share of consumption covered by renewables (%)"
    )
    total_renewable_mwh: Optional[float] = Field(
        None, description="Total renewable generation (MWh)"
    )
    hour_of_day: Optional[int] = Field(
        None, description="Hour of day (0-23), captures intraday price pattern"
    )


class PredictionResponse(BaseModel):
    timestamp: datetime
    predicted_price_eur_mwh: float
    confidence_interval: tuple[float, float]
    model_version: str
    features_used: dict


class DailyPredictionPoint(BaseModel):
    hour: str
    actual_price_eur_mwh: Optional[float]
    predicted_price_eur_mwh: Optional[float]


class DailyPredictionsResponse(BaseModel):
    date: str
    rmse_eur_mwh: Optional[float]
    points: list[DailyPredictionPoint]


class ModelInfo(BaseModel):
    model_version: str
    algorithm: str
    stage: str
    trained_at: Optional[datetime]
    promoted_at: Optional[datetime]
    metrics: dict


class DriftStatus(BaseModel):
    status: str  # "stable" | "monitor" | "drift_detected"
    checked_at: datetime
    details: dict
