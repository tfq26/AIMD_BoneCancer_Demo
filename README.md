# AIMD Bone Disease Demo

Python full-stack demo for classifying x-ray studies as `bone_cancer`, `osteoporosis`, `osteomyelitis`, `pagets_disease`, or `normal` using a SageMaker-hosted multimodal model.

## Architecture

- `frontend/app.py`: Streamlit frontend styled to match the Cloud Lab brutalist design system.
- `backend/app/main.py`: FastAPI backend that accepts image uploads plus patient metrics, stores the image in S3, invokes a SageMaker endpoint, and returns the prediction.
- `training/train.py`: PyTorch training script designed for SageMaker Script Mode.
- `training/inference.py`: SageMaker inference entrypoint that accepts JSON with a base64 image and tabular metrics.
- `scripts/deploy_endpoint.py`: Train and deploy helper using the SageMaker Python SDK.

## Patient Metrics Included

The demo UI and model use these tabular features alongside the x-ray:

- `bone_density`
- `bo_score`
- `age`
- `alkaline_phosphatase`
- `pain_score`
- `lesion_size_mm`
- `inflammation_marker`

You can rename or swap metrics later as long as the frontend, backend, and training metadata stay aligned.

## Expected Training Dataset Layout

Upload the SageMaker training channel so it looks like this:

```text
training/
├── metadata.csv
└── images/
    ├── study-001.png
    ├── study-002.png
    └── ...
```

`metadata.csv` should include:

```csv
image_path,label,bone_density,bo_score,age,alkaline_phosphatase,pain_score,lesion_size_mm,inflammation_marker,split
study-001.png,bone_cancer,0.78,0.62,61,190,8.0,34,0.51,train
study-002.png,osteoporosis,0.64,0.14,72,101,4.5,6,0.11,train
study-003.png,normal,1.13,0.08,45,88,1.0,0,0.04,val
```

If `split` is omitted, the training script creates a random train/validation split.

## Local Setup

1. Create a virtual environment and install dependencies.
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and fill in your AWS values.
3. Export the environment variables into your shell.
   ```bash
   set -a
   source .env
   set +a
   ```

## Run The Backend

```bash
uvicorn backend.app.main:app --reload
```

The backend exposes:

- `GET /health`
- `POST /api/v1/predict`

The prediction endpoint expects multipart form data with the image file and all metric fields.

## Run The Frontend

```bash
streamlit run frontend/app.py
```

By default, the UI calls `http://localhost:8000`, but you can override that from the sidebar or with `FRONTEND_API_BASE_URL`.

## Train And Deploy The SageMaker Model

Point the script at your training data in S3 and your SageMaker execution role:

```bash
python3 scripts/deploy_endpoint.py \
  --role-arn "$SAGEMAKER_ROLE_ARN" \
  --training-data-s3 "$TRAINING_DATA_S3_URI" \
  --endpoint-name "$SAGEMAKER_ENDPOINT_NAME"
```

That script will:

1. Launch a SageMaker PyTorch training job with `training/train.py`.
2. Package the trained model artifact.
3. Deploy `training/inference.py` behind a real-time SageMaker endpoint.

## Development Note

`USE_MOCK_PREDICTOR=true` is enabled in the sample env file so the frontend and backend can be exercised before the SageMaker endpoint exists. Switch it to `false` once `S3_BUCKET` and `SAGEMAKER_ENDPOINT_NAME` are configured for live inference.
