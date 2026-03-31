from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


DEFAULT_METRIC_COLUMNS = [
    "bone_density",
    "bo_score",
    "age",
    "alkaline_phosphatase",
    "pain_score",
    "lesion_size_mm",
    "inflammation_marker",
]


@dataclass
class Sample:
    image_path: str
    metrics: list[float]
    label_index: int


class BoneStudyDataset(Dataset):
    def __init__(
        self,
        dataframe: pd.DataFrame,
        root_dir: Path,
        metric_columns: list[str],
        label_to_index: dict[str, int],
        train: bool,
    ) -> None:
        self.root_dir = root_dir
        self.metric_columns = metric_columns
        self.label_to_index = label_to_index
        self.samples = [
            Sample(
                image_path=row["image_path"],
                metrics=[float(row[column]) for column in metric_columns],
                label_index=label_to_index[str(row["label"])],
            )
            for _, row in dataframe.iterrows()
        ]
        self.transform = transforms.Compose(
            [
                transforms.Resize((256, 256)),
                transforms.RandomHorizontalFlip() if train else transforms.Lambda(lambda image: image),
                transforms.ColorJitter(brightness=0.05, contrast=0.05) if train else transforms.Lambda(lambda image: image),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sample = self.samples[index]
        image = Image.open(self.root_dir / sample.image_path).convert("RGB")
        image_tensor = self.transform(image)
        metric_tensor = torch.tensor(sample.metrics, dtype=torch.float32)
        label_tensor = torch.tensor(sample.label_index, dtype=torch.long)
        return image_tensor, metric_tensor, label_tensor


class MultiModalBoneClassifier(nn.Module):
    def __init__(self, num_metrics: int, num_classes: int) -> None:
        super().__init__()
        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        image_features = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.image_encoder = backbone

        self.metric_encoder = nn.Sequential(
            nn.Linear(num_metrics, 32),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.Dropout(0.2),
            nn.Linear(32, 32),
            nn.ReLU(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(image_features + 32, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, images: torch.Tensor, metrics: torch.Tensor) -> torch.Tensor:
        image_features = self.image_encoder(images)
        metric_features = self.metric_encoder(metrics)
        combined = torch.cat([image_features, metric_features], dim=1)
        return self.classifier(combined)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a multimodal bone disease classifier for SageMaker.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--metadata-file", type=str, default="metadata.csv")
    parser.add_argument("--image-root", type=str, default="images")
    parser.add_argument("--metric-columns", type=str, default=",".join(DEFAULT_METRIC_COLUMNS))
    parser.add_argument("--label-column", type=str, default="label")
    parser.add_argument("--train-split", type=float, default=0.8)
    return parser.parse_args()


def resolve_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    training_dir = Path(os.environ.get("SM_CHANNEL_TRAINING", "./data/training"))
    model_dir = Path(os.environ.get("SM_MODEL_DIR", "./model-artifacts"))
    training_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    return training_dir, model_dir


def split_dataframe(dataframe: pd.DataFrame, train_split: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    if "split" in dataframe.columns:
        train_df = dataframe[dataframe["split"].str.lower() == "train"].copy()
        val_df = dataframe[dataframe["split"].str.lower().isin({"val", "validation"})].copy()
        if not train_df.empty and not val_df.empty:
            return train_df, val_df

    shuffled = dataframe.sample(frac=1.0, random_state=42).reset_index(drop=True)
    cutoff = max(1, int(len(shuffled) * train_split))
    return shuffled.iloc[:cutoff].copy(), shuffled.iloc[cutoff:].copy()


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, metrics, labels in loader:
            images = images.to(device)
            metrics = metrics.to(device)
            labels = labels.to(device)
            logits = model(images, metrics)
            loss = criterion(logits, labels)
            total_loss += loss.item() * labels.size(0)
            predictions = logits.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    average_loss = total_loss / max(total, 1)
    accuracy = correct / max(total, 1)
    return average_loss, accuracy


def train() -> None:
    args = parse_args()
    training_dir, model_dir = resolve_paths(args)

    metric_columns = [column.strip() for column in args.metric_columns.split(",") if column.strip()]
    dataframe = pd.read_csv(training_dir / args.metadata_file)
    label_column = args.label_column

    required_columns = {"image_path", label_column, *metric_columns}
    missing_columns = required_columns.difference(dataframe.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    dataframe = dataframe.rename(columns={label_column: "label"})
    label_to_index = {
        label: index
        for index, label in enumerate(sorted(dataframe["label"].astype(str).unique().tolist()))
    }
    train_df, val_df = split_dataframe(dataframe, args.train_split)

    train_dataset = BoneStudyDataset(
        dataframe=train_df,
        root_dir=training_dir / args.image_root,
        metric_columns=metric_columns,
        label_to_index=label_to_index,
        train=True,
    )
    val_dataset = BoneStudyDataset(
        dataframe=val_df,
        root_dir=training_dir / args.image_root,
        metric_columns=metric_columns,
        label_to_index=label_to_index,
        train=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MultiModalBoneClassifier(
        num_metrics=len(metric_columns),
        num_classes=len(label_to_index),
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    best_accuracy = -1.0
    best_state = None
    history: list[dict[str, float]] = []

    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for images, metrics, labels in train_loader:
            images = images.to(device)
            metrics = metrics.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images, metrics)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            running_correct += (logits.argmax(dim=1) == labels).sum().item()
            running_total += labels.size(0)

        train_loss = running_loss / max(running_total, 1)
        train_accuracy = running_correct / max(running_total, 1)
        val_loss, val_accuracy = evaluate(model, val_loader, device)
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
            }
        )
        print(
            json.dumps(
                {
                    "epoch": epoch + 1,
                    "train_loss": round(train_loss, 4),
                    "train_accuracy": round(train_accuracy, 4),
                    "val_loss": round(val_loss, 4),
                    "val_accuracy": round(val_accuracy, 4),
                }
            )
        )

        if val_accuracy >= best_accuracy:
            best_accuracy = val_accuracy
            best_state = model.state_dict()

    artifact = {
        "model_state_dict": best_state or model.state_dict(),
        "label_to_index": label_to_index,
        "metric_columns": metric_columns,
        "history": history,
        "image_root": args.image_root,
    }
    torch.save(artifact, model_dir / "model.pth")

    with open(model_dir / "model_metadata.json", "w", encoding="utf-8") as handle:
        json.dump(
            {
                "label_to_index": label_to_index,
                "metric_columns": metric_columns,
                "history": history,
            },
            handle,
            indent=2,
        )


if __name__ == "__main__":
    train()

