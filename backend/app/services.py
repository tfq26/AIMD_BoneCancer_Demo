from __future__ import annotations

import base64
import json
import mimetypes
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import boto3
from botocore.exceptions import BotoCoreError, ClientError

from .config import Settings
from .models import PredictionResponse


class PredictionService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.s3_client = boto3.client("s3", region_name=settings.aws_region)
        self.runtime_client = boto3.client("sagemaker-runtime", region_name=settings.aws_region)

    def predict(
        self,
        *,
        image_bytes: bytes,
        filename: str,
        content_type: str,
        metrics: dict[str, float],
    ) -> PredictionResponse:
        s3_uri = self.upload_image(
            image_bytes=image_bytes,
            filename=filename,
            content_type=content_type,
        )

        if self.settings.use_mock_predictor:
            response = self._mock_prediction(metrics)
            return self._normalize_response(response, s3_uri=s3_uri, metrics=metrics)

        if not self.settings.has_aws_inference_config:
            raise RuntimeError(
                "S3_BUCKET and SAGEMAKER_ENDPOINT_NAME must be configured when mock mode is disabled."
            )

        payload = {
            "image_b64": base64.b64encode(image_bytes).decode("utf-8"),
            "filename": filename,
            "content_type": content_type,
            "s3_uri": s3_uri,
            "metrics": metrics,
        }

        try:
            response = self.runtime_client.invoke_endpoint(
                EndpointName=self.settings.sagemaker_endpoint_name,
                ContentType="application/json",
                Body=json.dumps(payload).encode("utf-8"),
            )
        except (ClientError, BotoCoreError) as exc:
            raise RuntimeError(f"Failed to invoke SageMaker endpoint: {exc}") from exc

        body = response["Body"].read().decode("utf-8")
        parsed = json.loads(body)
        return self._normalize_response(parsed, s3_uri=s3_uri, metrics=metrics)

    def upload_image(self, *, image_bytes: bytes, filename: str, content_type: str) -> str:
        if not self.settings.s3_bucket:
            if self.settings.use_mock_predictor:
                return f"mock://local-upload/{Path(filename).name}"
            raise RuntimeError("S3_BUCKET must be configured before uploads can be processed.")

        suffix = Path(filename).suffix or mimetypes.guess_extension(content_type) or ".bin"
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        key = f"{self.settings.s3_prefix.rstrip('/')}/{timestamp}-{uuid4().hex}{suffix}"

        try:
            self.s3_client.put_object(
                Bucket=self.settings.s3_bucket,
                Key=key,
                Body=image_bytes,
                ContentType=content_type,
            )
        except (ClientError, BotoCoreError) as exc:
            raise RuntimeError(f"Failed to upload image to S3: {exc}") from exc

        return f"s3://{self.settings.s3_bucket}/{key}"

    def _normalize_response(
        self,
        payload: dict[str, object],
        *,
        s3_uri: str,
        metrics: dict[str, float],
    ) -> PredictionResponse:
        probabilities = {
            label: float(score)
            for label, score in (payload.get("probabilities") or {}).items()
        }
        predicted_label = str(payload.get("predicted_label") or "")

        if not predicted_label and probabilities:
            predicted_label = max(probabilities, key=probabilities.get)

        if not predicted_label:
            raise RuntimeError("Prediction payload did not include a predicted label.")

        confidence = float(payload.get("confidence", probabilities.get(predicted_label, 0.0)))
        disease_bucket = self._map_bucket(predicted_label)
        summary = str(
            payload.get("summary")
            or f"Model classified the study as {predicted_label.replace('_', ' ')} with {confidence:.1%} confidence."
        )

        return PredictionResponse(
            predicted_label=predicted_label,
            disease_bucket=disease_bucket,
            confidence=confidence,
            probabilities=probabilities,
            s3_uri=s3_uri,
            endpoint_name=self.settings.sagemaker_endpoint_name or "mock-local",
            metrics=metrics,
            summary=summary,
        )

    def _map_bucket(self, predicted_label: str) -> str:
        if predicted_label == "bone_cancer":
            return "bone_cancer"
        if predicted_label == "normal":
            return "normal"
        return "bone_disease"

    def _mock_prediction(self, metrics: dict[str, float]) -> dict[str, object]:
        bone_density = metrics["bone_density"]
        bo_score = metrics["bo_score"]
        inflammation_marker = metrics["inflammation_marker"]
        alkaline_phosphatase = metrics["alkaline_phosphatase"]
        pain_score = metrics["pain_score"]
        lesion_size_mm = metrics["lesion_size_mm"]

        scores = {
            "bone_cancer": 0.15 + max(0.0, min(0.45, lesion_size_mm / 100.0)) + max(0.0, min(0.2, pain_score / 50.0)),
            "osteoporosis": 0.18 + max(0.0, (1.2 - bone_density) * 0.45),
            "osteomyelitis": 0.12 + max(0.0, inflammation_marker * 0.35) + max(0.0, bo_score * 0.15),
            "pagets_disease": 0.10 + max(0.0, min(0.35, alkaline_phosphatase / 400.0)),
            "normal": 0.25,
        }

        total = sum(scores.values())
        probabilities = {label: round(value / total, 4) for label, value in scores.items()}
        predicted_label = max(probabilities, key=probabilities.get)
        confidence = probabilities[predicted_label]

        return {
            "predicted_label": predicted_label,
            "confidence": confidence,
            "probabilities": probabilities,
            "summary": "Mock predictor is enabled. The score reflects the current metric profile and is intended for local demo wiring only.",
        }
