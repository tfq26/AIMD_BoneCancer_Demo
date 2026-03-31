from __future__ import annotations

import json
import os
from datetime import datetime

import requests
import streamlit as st


DEFAULT_API_BASE_URL = os.getenv("FRONTEND_API_BASE_URL", "http://localhost:8000")
DEFAULT_METRICS = {
    "bone_density": 0.92,
    "bo_score": 0.25,
    "age": 58,
    "alkaline_phosphatase": 130.0,
    "pain_score": 5.0,
    "lesion_size_mm": 18.0,
    "inflammation_marker": 0.35,
}


def add_log(message: str) -> None:
    timestamp = datetime.now().strftime("%H:%M:%S")
    st.session_state.setdefault("logs", [])
    st.session_state["logs"].insert(0, f"[{timestamp}] {message}")
    st.session_state["logs"] = st.session_state["logs"][:12]


@st.cache_data(ttl=15)
def fetch_health(base_url: str) -> dict[str, object]:
    response = requests.get(f"{base_url.rstrip('/')}/health", timeout=5)
    response.raise_for_status()
    return response.json()


def render_probability_table(probabilities: dict[str, float]) -> str:
    rows = []
    for label, score in sorted(probabilities.items(), key=lambda item: item[1], reverse=True):
        rows.append(
            f"""
            <tr>
                <td>{label.replace('_', ' ').title()}</td>
                <td>{score:.1%}</td>
            </tr>
            """
        )
    return f"""
    <table class="prob-table">
        <thead>
            <tr>
                <th>Label</th>
                <th>Confidence</th>
            </tr>
        </thead>
        <tbody>
            {''.join(rows)}
        </tbody>
    </table>
    """


st.set_page_config(
    page_title="Cloud Lab Bone Imaging",
    page_icon="X",
    layout="wide",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@600;800&family=Inter:wght@400;500;600&display=swap');

    :root {
        --bg: #ffffff;
        --text: #000000;
        --border: #000000;
        --muted: #f4f4f4;
        --accent: #000000;
        --danger: #ff0000;
        --success: #00aa00;
    }

    html, body, [class*="css"] {
        font-family: "Inter", sans-serif;
        background: var(--bg);
        color: var(--text);
    }

    .stApp {
        background: var(--bg);
    }

    .block-container {
        max-width: 100%;
        padding-top: 1.25rem;
        padding-bottom: 1.25rem;
    }

    section[data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 2px solid #000000;
    }

    section[data-testid="stSidebar"] * {
        color: #000000;
    }

    .panel, .hero, .metric-card, .log-panel, .result-card, .flow-card {
        border: 3px solid #000000;
        background: #ffffff;
        padding: 1rem;
    }

    .hero h1, .hero h2, .result-card h3, .log-panel h3, .flow-card h3 {
        font-family: "Outfit", sans-serif;
        margin: 0;
        color: #000000;
    }

    .hero h1 {
        font-size: 2.5rem;
        font-weight: 800;
        line-height: 1;
        margin-bottom: 0.5rem;
    }

    .hero p, .flow-card p, .result-card p {
        margin-bottom: 0;
        font-size: 0.98rem;
    }

    .status-strip {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.75rem;
        margin: 1rem 0;
    }

    .metric-card .eyebrow {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-weight: 600;
    }

    .metric-card .value {
        font-family: "Outfit", sans-serif;
        font-size: 1.6rem;
        font-weight: 800;
        margin-top: 0.25rem;
    }

    .metric-card .meta {
        font-family: monospace;
        font-size: 0.82rem;
        margin-top: 0.4rem;
    }

    .prob-table {
        width: 100%;
        border-collapse: collapse;
        margin-top: 0.75rem;
    }

    .prob-table th, .prob-table td {
        border: 2px solid #000000;
        padding: 0.55rem 0.7rem;
        text-align: left;
        font-family: monospace;
    }

    .prob-table th {
        background: #f4f4f4;
    }

    .log-panel pre {
        font-family: monospace;
        white-space: pre-wrap;
        margin: 0;
        font-size: 0.85rem;
        line-height: 1.45;
    }

    .flow {
        display: flex;
        gap: 0.75rem;
        flex-wrap: wrap;
        margin-top: 0.75rem;
    }

    .flow-node {
        border: 2px solid #000000;
        padding: 0.75rem 1rem;
        font-family: monospace;
        font-weight: 600;
    }

    .stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
        border-radius: 0 !important;
        border: 2px solid #000000 !important;
        background: #000000 !important;
        color: #ffffff !important;
        font-weight: 600 !important;
        box-shadow: 8px 8px 0 #000000 !important;
    }

    .stButton > button:active, .stDownloadButton > button:active, .stFormSubmitButton > button:active {
        transform: translate(2px, 2px);
        box-shadow: 6px 6px 0 #000000 !important;
    }

    .stNumberInput input, .stTextInput input {
        border-radius: 0 !important;
        border: 2px solid #000000 !important;
    }

    .stFileUploader section {
        border-radius: 0 !important;
        border: 2px solid #000000 !important;
        background: #f4f4f4 !important;
    }

    @media (max-width: 900px) {
        .status-strip {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.session_state.setdefault("prediction_result", None)
st.session_state.setdefault("logs", [])

st.markdown(
    """
    <div class="hero">
        <h1>Cloud Lab // Bone Imaging Triage</h1>
        <p>Upload an x-ray, attach patient metrics, persist the study to S3, and score it against a SageMaker-hosted multimodal classifier.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## Intake Controls")
    api_base_url = st.text_input("Backend API URL", value=DEFAULT_API_BASE_URL)

    with st.form("bone-imaging-form"):
        uploaded_file = st.file_uploader(
            "X-ray Image",
            type=["png", "jpg", "jpeg"],
            help="Accepted formats: PNG or JPEG.",
        )
        bone_density = st.number_input("Bone Density", min_value=0.1, max_value=3.0, value=float(DEFAULT_METRICS["bone_density"]), step=0.01)
        bo_score = st.number_input("BO Score", min_value=0.0, max_value=5.0, value=float(DEFAULT_METRICS["bo_score"]), step=0.01)
        age = st.number_input("Age", min_value=1, max_value=120, value=int(DEFAULT_METRICS["age"]), step=1)
        alkaline_phosphatase = st.number_input("Alkaline Phosphatase", min_value=1.0, max_value=1000.0, value=float(DEFAULT_METRICS["alkaline_phosphatase"]), step=1.0)
        pain_score = st.number_input("Pain Score", min_value=0.0, max_value=10.0, value=float(DEFAULT_METRICS["pain_score"]), step=0.1)
        lesion_size_mm = st.number_input("Lesion Size (mm)", min_value=0.0, max_value=250.0, value=float(DEFAULT_METRICS["lesion_size_mm"]), step=0.5)
        inflammation_marker = st.number_input("Inflammation Marker", min_value=0.0, max_value=5.0, value=float(DEFAULT_METRICS["inflammation_marker"]), step=0.01)
        submitted = st.form_submit_button("Send To SageMaker")

if submitted:
    if uploaded_file is None:
        st.error("Attach an x-ray image before sending the study.")
        add_log("❌ Submission blocked: no image attached.")
    else:
        metrics = {
            "bone_density": bone_density,
            "bo_score": bo_score,
            "age": age,
            "alkaline_phosphatase": alkaline_phosphatase,
            "pain_score": pain_score,
            "lesion_size_mm": lesion_size_mm,
            "inflammation_marker": inflammation_marker,
        }

        add_log("> Packaging multipart request for backend ingestion.")
        try:
            response = requests.post(
                f"{api_base_url.rstrip('/')}/api/v1/predict",
                data=metrics,
                files={
                    "file": (
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                        uploaded_file.type or "application/octet-stream",
                    )
                },
                timeout=60,
            )
            response.raise_for_status()
            st.session_state["prediction_result"] = response.json()
            add_log("✅ Study uploaded to backend, persisted to S3, and scored by inference service.")
        except requests.RequestException as exc:
            st.session_state["prediction_result"] = None
            error_message = getattr(exc.response, "text", str(exc))
            add_log(f"❌ Backend request failed: {error_message}")
            st.error(error_message)

try:
    health = fetch_health(api_base_url)
    add_log("> Health probe succeeded against backend API.")
except requests.RequestException as exc:
    health = {
        "status": "offline",
        "mock_mode": False,
        "s3_bucket_configured": False,
        "sagemaker_endpoint_configured": False,
        "aws_region": "unavailable",
        "error": str(exc),
    }

prediction = st.session_state["prediction_result"]
current_verdict = prediction["predicted_label"].replace("_", " ").upper() if prediction else "WAITING"
current_confidence = f"{prediction['confidence']:.1%}" if prediction else "n/a"

status_html = f"""
<div class="status-strip">
    <div class="metric-card">
        <div class="eyebrow">Backend</div>
        <div class="value">{str(health.get("status", "offline")).upper()}</div>
        <div class="meta">region={health.get("aws_region", "n/a")}</div>
    </div>
    <div class="metric-card">
        <div class="eyebrow">Inference Mode</div>
        <div class="value">{'MOCK' if health.get('mock_mode') else 'LIVE'}</div>
        <div class="meta">sagemaker={health.get('sagemaker_endpoint_configured')}</div>
    </div>
    <div class="metric-card">
        <div class="eyebrow">S3 Bucket</div>
        <div class="value">{'READY' if health.get('s3_bucket_configured') else 'MISSING'}</div>
        <div class="meta">upload_target</div>
    </div>
    <div class="metric-card">
        <div class="eyebrow">Current Verdict</div>
        <div class="value">{current_verdict}</div>
        <div class="meta">confidence={current_confidence}</div>
    </div>
</div>
"""
st.markdown(status_html, unsafe_allow_html=True)

left_col, right_col = st.columns([1.1, 1.4], gap="large")

with left_col:
    st.markdown(
        """
        <div class="flow-card">
            <h3>Processing Flow</h3>
            <p>Every study follows the same path so the UI can stay thin while the backend handles persistence and inference.</p>
            <div class="flow">
                <div class="flow-node">1. Browser Intake</div>
                <div class="flow-node">2. FastAPI Upload</div>
                <div class="flow-node">3. S3 Storage</div>
                <div class="flow-node">4. SageMaker Endpoint</div>
                <div class="flow-node">5. Clinical Triage Result</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if uploaded_file is not None:
        st.image(uploaded_file, use_column_width=True)
    else:
        st.markdown(
            """
            <div class="panel">
                <strong>No study loaded.</strong><br/>
                Upload an x-ray from the sidebar to preview it here before sending it for inference.
            </div>
            """,
            unsafe_allow_html=True,
        )

with right_col:
    if prediction:
        prediction_html = f"""
        <div class="result-card">
            <h3>Model Response</h3>
            <p><strong>Predicted Label:</strong> {prediction['predicted_label'].replace('_', ' ').title()}</p>
            <p><strong>Disease Bucket:</strong> {prediction['disease_bucket'].replace('_', ' ').title()}</p>
            <p><strong>Confidence:</strong> {prediction['confidence']:.1%}</p>
            <p><strong>Storage:</strong> {prediction['s3_uri']}</p>
            <p><strong>Endpoint:</strong> {prediction['endpoint_name']}</p>
            <p><strong>Summary:</strong> {prediction['summary']}</p>
        </div>
        """
        st.markdown(prediction_html, unsafe_allow_html=True)
        st.markdown(render_probability_table(prediction["probabilities"]), unsafe_allow_html=True)
        st.markdown("### Request Payload")
        st.code(json.dumps(prediction["metrics"], indent=2), language="json")
    else:
        st.markdown(
            """
            <div class="result-card">
                <h3>Model Response</h3>
                <p>No inference has been run yet. Submit an image and metrics from the left sidebar to generate a triage response.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown(
    f"""
    <div class="log-panel">
        <h3>Technical Log</h3>
        <pre>{chr(10).join(st.session_state.get('logs', ['> UI initialized and waiting for a study.']))}</pre>
    </div>
    """,
    unsafe_allow_html=True,
)
