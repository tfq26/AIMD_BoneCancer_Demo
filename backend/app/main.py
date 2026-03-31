from __future__ import annotations

from functools import lru_cache

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .config import Settings, get_settings
from .models import PredictionResponse
from .services import PredictionService


SUPPORTED_IMAGE_TYPES = {"image/png", "image/jpeg", "image/jpg"}

app = FastAPI(title=get_settings().app_name)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def get_prediction_service() -> PredictionService:
    return PredictionService(get_settings())


@app.get("/")
def read_root(settings: Settings = Depends(get_settings)) -> dict[str, str]:
    return {"message": f"{settings.app_name} is running."}


@app.get("/health")
def health(settings: Settings = Depends(get_settings)) -> dict[str, object]:
    return {
        "status": "ok",
        "mock_mode": settings.use_mock_predictor,
        "s3_bucket_configured": bool(settings.s3_bucket),
        "sagemaker_endpoint_configured": bool(settings.sagemaker_endpoint_name),
        "aws_region": settings.aws_region,
    }


@app.post("/api/v1/predict", response_model=PredictionResponse)
async def predict(
    file: UploadFile = File(...),
    bone_density: float = Form(...),
    bo_score: float = Form(...),
    age: int = Form(...),
    alkaline_phosphatase: float = Form(...),
    pain_score: float = Form(...),
    lesion_size_mm: float = Form(...),
    inflammation_marker: float = Form(...),
    service: PredictionService = Depends(get_prediction_service),
) -> PredictionResponse:
    if file.content_type not in SUPPORTED_IMAGE_TYPES:
        raise HTTPException(status_code=400, detail="Only PNG and JPEG images are supported.")

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")

    metrics = {
        "bone_density": float(bone_density),
        "bo_score": float(bo_score),
        "age": float(age),
        "alkaline_phosphatase": float(alkaline_phosphatase),
        "pain_score": float(pain_score),
        "lesion_size_mm": float(lesion_size_mm),
        "inflammation_marker": float(inflammation_marker),
    }

    try:
        return service.predict(
            image_bytes=image_bytes,
            filename=file.filename or "bone-study.png",
            content_type=file.content_type or "application/octet-stream",
            metrics=metrics,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

