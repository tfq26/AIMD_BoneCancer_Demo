from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import torch
from PIL import Image
from torchvision import models, transforms


class MultiModalBoneClassifier(torch.nn.Module):
    def __init__(self, num_metrics: int, num_classes: int) -> None:
        super().__init__()
        backbone = models.resnet18(weights=None)
        image_features = backbone.fc.in_features
        backbone.fc = torch.nn.Identity()
        self.image_encoder = backbone

        self.metric_encoder = torch.nn.Sequential(
            torch.nn.Linear(num_metrics, 32),
            torch.nn.ReLU(),
            torch.nn.BatchNorm1d(32),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(32, 32),
            torch.nn.ReLU(),
        )
        self.classifier = torch.nn.Sequential(
            torch.nn.Linear(image_features + 32, 128),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.3),
            torch.nn.Linear(128, num_classes),
        )

    def forward(self, images: torch.Tensor, metrics: torch.Tensor) -> torch.Tensor:
        image_features = self.image_encoder(images)
        metric_features = self.metric_encoder(metrics)
        combined = torch.cat([image_features, metric_features], dim=1)
        return self.classifier(combined)


def model_fn(model_dir: str) -> dict[str, object]:
    artifact_path = Path(model_dir) / "model.pth"
    artifact = torch.load(artifact_path, map_location="cpu")
    label_to_index = artifact["label_to_index"]
    index_to_label = {index: label for label, index in label_to_index.items()}
    metric_columns = artifact["metric_columns"]

    model = MultiModalBoneClassifier(
        num_metrics=len(metric_columns),
        num_classes=len(label_to_index),
    )
    model.load_state_dict(artifact["model_state_dict"])
    model.eval()

    return {
        "model": model,
        "metric_columns": metric_columns,
        "index_to_label": index_to_label,
        "transform": transforms.Compose(
            [
                transforms.Resize((256, 256)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        ),
    }


def input_fn(request_body: bytes | str, request_content_type: str) -> dict[str, object]:
    if request_content_type != "application/json":
        raise ValueError("Only application/json requests are supported.")

    if isinstance(request_body, bytes):
        request_body = request_body.decode("utf-8")
    return json.loads(request_body)


def predict_fn(input_data: dict[str, object], model_bundle: dict[str, object]) -> dict[str, object]:
    image_bytes = base64.b64decode(input_data["image_b64"])
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    transform = model_bundle["transform"]
    image_tensor = transform(image).unsqueeze(0)

    metric_columns = model_bundle["metric_columns"]
    provided_metrics = input_data["metrics"]
    metric_tensor = torch.tensor(
        [[float(provided_metrics[column]) for column in metric_columns]],
        dtype=torch.float32,
    )

    model = model_bundle["model"]
    with torch.no_grad():
        logits = model(image_tensor, metric_tensor)
        probabilities = torch.softmax(logits, dim=1).squeeze(0)

    index_to_label = model_bundle["index_to_label"]
    probability_map = {
        index_to_label[index]: float(probabilities[index].item())
        for index in range(probabilities.shape[0])
    }
    predicted_index = int(probabilities.argmax().item())
    predicted_label = index_to_label[predicted_index]
    confidence = probability_map[predicted_label]

    if predicted_label == "bone_cancer":
        summary = "Model flagged features most consistent with bone cancer. Prioritize expert review."
    elif predicted_label == "normal":
        summary = "Model found no dominant disease pattern in the current study."
    else:
        summary = f"Model flagged findings most consistent with {predicted_label.replace('_', ' ')}."

    return {
        "predicted_label": predicted_label,
        "confidence": confidence,
        "probabilities": probability_map,
        "summary": summary,
        "source_s3_uri": input_data.get("s3_uri"),
    }


def output_fn(prediction: dict[str, object], accept: str) -> tuple[str, str]:
    if accept not in {"application/json", "*/*"}:
        raise ValueError("Only application/json responses are supported.")
    return json.dumps(prediction), "application/json"

