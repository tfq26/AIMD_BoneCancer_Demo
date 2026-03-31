from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_csv(value: str | None, default: list[str]) -> list[str]:
    if not value:
        return default
    parsed = [item.strip() for item in value.split(",") if item.strip()]
    return parsed or default


@dataclass(frozen=True)
class Settings:
    app_name: str = "Bone Disease Inference API"
    aws_region: str = "us-east-1"
    s3_bucket: str = ""
    s3_prefix: str = "bone-disease/uploads"
    sagemaker_endpoint_name: str = ""
    use_mock_predictor: bool = False
    cors_origins: list[str] = field(default_factory=lambda: ["http://localhost:8501"])

    @property
    def has_aws_inference_config(self) -> bool:
        return bool(self.s3_bucket and self.sagemaker_endpoint_name)

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            app_name=os.getenv("APP_NAME", cls.app_name),
            aws_region=os.getenv("AWS_REGION", cls.aws_region),
            s3_bucket=os.getenv("S3_BUCKET", ""),
            s3_prefix=os.getenv("S3_PREFIX", cls.s3_prefix),
            sagemaker_endpoint_name=os.getenv("SAGEMAKER_ENDPOINT_NAME", ""),
            use_mock_predictor=_parse_bool(os.getenv("USE_MOCK_PREDICTOR"), default=False),
            cors_origins=_parse_csv(
                os.getenv("BACKEND_CORS_ORIGINS"),
                default=["http://localhost:8501"],
            ),
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_env()

