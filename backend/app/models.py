from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


METRIC_FIELDS = [
    "bone_density",
    "bo_score",
    "age",
    "alkaline_phosphatase",
    "pain_score",
    "lesion_size_mm",
    "inflammation_marker",
]


class PredictionResponse(BaseModel):
    predicted_label: str
    disease_bucket: Literal["bone_cancer", "bone_disease", "normal"]
    confidence: float = Field(ge=0.0, le=1.0)
    probabilities: dict[str, float]
    s3_uri: str
    endpoint_name: str
    metrics: dict[str, float]
    summary: str

