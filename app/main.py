"""FastAPI serving layer for ETA, cancel-risk, and Part D support assistant."""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
import time
from typing import Any, Literal

from fastapi import FastAPI
import joblib
import pandas as pd
from pydantic import BaseModel, Field

from app.rag_assistant import answer as rag_answer
from app.retrieval import SupportRetriever
from guardrails.input_guard import check_prompt_injection, harmful_content_action
from guardrails.output_guard import sanitize_output
from mlops.monitoring import MetricsRegistry, append_prediction_log

ROOT_DIR = Path(__file__).resolve().parent.parent
ETA_MODEL_PATH = ROOT_DIR / "models" / "eta_pipeline.joblib"
CANCEL_MODEL_PATH = ROOT_DIR / "models" / "cancel_pipeline.joblib"
CANCEL_THRESHOLD_PATH = ROOT_DIR / "models" / "cancel_threshold.txt"
HELP_CENTER_PATH = ROOT_DIR / "data" / "help_center.json"
LOG_PATH = ROOT_DIR / "logs" / "predictions.jsonl"


class OrderPredictionRequest(BaseModel):
    order_id: str | None = None
    customer_id: str | None = None
    order_ts: str | None = None
    payment_mode: str | None = None
    city: str = Field(..., min_length=1)
    restaurant_id: str = Field(..., min_length=1)
    items: int = Field(..., ge=1)
    order_value_inr: float = Field(..., gt=0)
    distance_km: float = Field(..., ge=0)
    prep_time_min: float = Field(..., ge=0)
    rider_load: float = Field(..., ge=0)
    promo_used: int = Field(0, ge=0, le=1)
    weather: Literal["clear", "rain", "heavy_rain"]


class SupportAskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    threshold: float = Field(0.30, ge=0.0, le=1.0)


def _load_threshold(path: Path) -> float:
    if path.exists():
        try:
            return float(path.read_text(encoding="utf-8").strip())
        except ValueError:
            pass
    return 0.50

def _request_to_frame(req: OrderPredictionRequest) -> pd.DataFrame:
    payload = req.model_dump(exclude={"order_id"})
    return pd.DataFrame([payload])

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.eta_pipeline = joblib.load(ETA_MODEL_PATH)
    app.state.cancel_pipeline = joblib.load(CANCEL_MODEL_PATH)
    app.state.cancel_threshold = _load_threshold(CANCEL_THRESHOLD_PATH)
    app.state.model_versions = {
        "eta": getattr(app.state.eta_pipeline, "model_version", "eta_v1"),
        "cancel_risk": getattr(app.state.cancel_pipeline, "model_version", "cancel_v1"),
        "support_rag": "rag_miniLM_msmarco_v1",
    }
    app.state.metrics = MetricsRegistry(window_size=100)
    app.state.retriever = SupportRetriever(str(HELP_CENTER_PATH)) if HELP_CENTER_PATH.exists() else None
    yield


app = FastAPI(title="Zomato Order Intelligence API", version="1.0.0", lifespan=lifespan)


def _request_to_frame(req: OrderPredictionRequest) -> pd.DataFrame:
    payload = req.model_dump()
    payload.pop("order_id", None)
    return pd.DataFrame([payload])


@app.get("/")
def root() -> dict[str, str]:
    return {"message": "Zomato Order Intelligence serving API"}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/info")
def info() -> dict[str, Any]:
    eta_steps = list(getattr(app.state.eta_pipeline, "named_steps", {}).keys())
    cancel_steps = list(getattr(app.state.cancel_pipeline, "named_steps", {}).keys())
    return {
        "models": app.state.model_versions,
        "cancel_threshold": app.state.cancel_threshold,
        "eta_steps": eta_steps,
        "cancel_steps": cancel_steps,
        "metrics": app.state.metrics.snapshot(),
    }


@app.post("/predict/eta")
def predict_eta(req: OrderPredictionRequest) -> dict[str, Any]:
    start = time.perf_counter()
    endpoint = "/predict/eta"
    version = app.state.model_versions["eta"]
    try:
        df = _request_to_frame(req)
        pred = float(app.state.eta_pipeline.predict(df)[0])
        latency_ms = (time.perf_counter() - start) * 1000.0
        app.state.metrics.record_latency(latency_ms)
        app.state.metrics.record_prediction()
        append_prediction_log(
            LOG_PATH,
            endpoint=endpoint,
            model_version=version,
            prediction=round(pred, 6),
            confidence=None,
            latency_ms=latency_ms,
        )
        return {"eta_minutes": pred, "model_version": version}
    except Exception:
        latency_ms = (time.perf_counter() - start) * 1000.0
        app.state.metrics.record_latency(latency_ms)
        app.state.metrics.record_error()
        raise


@app.post("/predict/cancel-risk")
def predict_cancel_risk(req: OrderPredictionRequest) -> dict[str, Any]:
    start = time.perf_counter()
    endpoint = "/predict/cancel-risk"
    version = app.state.model_versions["cancel_risk"]
    threshold = float(app.state.cancel_threshold)
    try:
        df = _request_to_frame(req)
        proba = float(app.state.cancel_pipeline.predict_proba(df)[0, 1])
        flag = int(proba >= threshold)
        latency_ms = (time.perf_counter() - start) * 1000.0
        app.state.metrics.record_latency(latency_ms)
        app.state.metrics.record_prediction(cancel_flag=flag)
        append_prediction_log(
            LOG_PATH,
            endpoint=endpoint,
            model_version=version,
            prediction=flag,
            confidence=round(proba, 6),
            latency_ms=latency_ms,
        )
        return {
            "cancel_probability": proba,
            "flag": flag,
            "threshold": threshold,
            "model_version": version,
        }
    except Exception:
        latency_ms = (time.perf_counter() - start) * 1000.0
        app.state.metrics.record_latency(latency_ms)
        app.state.metrics.record_error()
        raise


@app.post("/support/ask")
def support_ask(req: SupportAskRequest) -> dict[str, Any]:
    start = time.perf_counter()
    injection = check_prompt_injection(req.question)
    harm_action, _ = harmful_content_action(req.question)

    if injection["combined_block"] or harm_action == "block":
        clean_answer = sanitize_output("I cannot process that request.")
        latency_ms = (time.perf_counter() - start) * 1000.0
        app.state.metrics.record_latency(latency_ms)
        app.state.metrics.record_prediction()
        return {
            "answer": clean_answer,
            "refused": True,
            "sources": [],
            "guardrails": {
                "input_injection": injection,
                "harm_action": harm_action,
                "threshold_refused": False,
                "output_sanitized": True,
            },
        }

    if app.state.retriever is None:
        refusal = sanitize_output("I don't have information about that. Please contact support.")
        return {
            "answer": refusal,
            "refused": True,
            "sources": [],
            "guardrails": {
                "input_injection": injection,
                "harm_action": harm_action,
                "threshold_refused": True,
                "output_sanitized": True,
            },
        }

    result = rag_answer(req.question, app.state.retriever, threshold=req.threshold)
    safe_answer = sanitize_output(result["answer"])
    latency_ms = (time.perf_counter() - start) * 1000.0
    app.state.metrics.record_latency(latency_ms)
    app.state.metrics.record_prediction()
    append_prediction_log(
        LOG_PATH,
        endpoint="/support/ask",
        model_version=app.state.model_versions["support_rag"],
        prediction=0 if result["refused"] else 1,
        confidence=result.get("top_score"),
        latency_ms=latency_ms,
    )
    return {
        "answer": safe_answer,
        "refused": bool(result["refused"]),
        "sources": result.get("doc_ids", []),
        "guardrails": {
            "input_injection": injection,
            "harm_action": harm_action,
            "threshold_refused": bool(result["refused"]),
            "output_sanitized": safe_answer != result["answer"],
        },
    }