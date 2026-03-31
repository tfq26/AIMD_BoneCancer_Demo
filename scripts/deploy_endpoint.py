from __future__ import annotations

import argparse
import os

import sagemaker
from sagemaker.deserializers import JSONDeserializer
from sagemaker.pytorch import PyTorch, PyTorchModel
from sagemaker.serializers import JSONSerializer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and deploy the bone disease SageMaker endpoint.")
    parser.add_argument("--role-arn", default=os.getenv("SAGEMAKER_ROLE_ARN"))
    parser.add_argument("--training-data-s3", default=os.getenv("TRAINING_DATA_S3_URI"))
    parser.add_argument("--endpoint-name", default=os.getenv("SAGEMAKER_ENDPOINT_NAME", "bone-disease-endpoint"))
    parser.add_argument("--train-instance-type", default=os.getenv("SAGEMAKER_TRAIN_INSTANCE", "ml.g4dn.xlarge"))
    parser.add_argument("--inference-instance-type", default=os.getenv("SAGEMAKER_INFERENCE_INSTANCE", "ml.m5.large"))
    parser.add_argument("--framework-version", default="2.4.1")
    parser.add_argument("--py-version", default="py311")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.role_arn:
        raise ValueError("Provide --role-arn or set SAGEMAKER_ROLE_ARN.")
    if not args.training_data_s3:
        raise ValueError("Provide --training-data-s3 or set TRAINING_DATA_S3_URI.")

    session = sagemaker.Session()
    estimator = PyTorch(
        entry_point="train.py",
        source_dir="training",
        role=args.role_arn,
        sagemaker_session=session,
        framework_version=args.framework_version,
        py_version=args.py_version,
        instance_count=1,
        instance_type=args.train_instance_type,
        hyperparameters={
            "epochs": args.epochs,
            "batch-size": args.batch_size,
            "learning-rate": args.learning_rate,
        },
    )
    estimator.fit({"training": args.training_data_s3}, wait=True)

    model = PyTorchModel(
        model_data=estimator.model_data,
        role=args.role_arn,
        sagemaker_session=session,
        framework_version=args.framework_version,
        py_version=args.py_version,
        entry_point="inference.py",
        source_dir="training",
    )
    predictor = model.deploy(
        initial_instance_count=1,
        instance_type=args.inference_instance_type,
        endpoint_name=args.endpoint_name,
        serializer=JSONSerializer(),
        deserializer=JSONDeserializer(),
    )
    print(f"Endpoint deployed: {predictor.endpoint_name}")


if __name__ == "__main__":
    main()

