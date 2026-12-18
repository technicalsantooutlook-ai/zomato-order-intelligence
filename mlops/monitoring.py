"""Thread-safe monitoring metrics and sanitized JSONL prediction logger."""
from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import numpy as np


class MetricsRegistry:
    def __init__(self, window_size: int = 100) -> None:
        self._lock = threading.Lock()
        self.total_predictions = 0
        self.total_errors = 0
        self._cancel_flags: deque[int] = deque(maxlen=window_size)
        self._latencies_ms: list[float] = []

    def record_prediction(self, cancel_flag: int | None = None) -> None:
        with self._lock:
            self.total_predictions += 1
            if cancel_flag is not None:
                self._cancel_flags.append(int(bool(cancel_flag)))

    def record_error(self) -> None:
        with self._lock:
            self.total_errors += 1

    def record_latency(self, latency_ms: float) -> None:
        with self._lock:
            self._latencies_ms.append(float(latency_ms))

    def snapshot(self) -> dict:
        with self._lock:
            lats = np.array(self._latencies_ms, dtype=float) if self._latencies_ms else np.array([0.0])
            gauge = float(np.mean(self._cancel_flags)) if self._cancel_flags else 0.0
            return {
                "total_predictions": self.total_predictions,
                "total_errors": self.total_errors,
                "cancel_flagged_gauge_last_100": round(gauge, 4),
                "p50_ms": round(float(np.percentile(lats, 50)), 3),
                "p95_ms": round(float(np.percentile(lats, 95)), 3),
                "p99_ms": round(float(np.percentile(lats, 99)), 3),
            }


def append_prediction_log(
    log_path: Path,
    *,
    endpoint: str,
    model_version: str,
    prediction: float | int,
    confidence: float | None,
    latency_ms: float,
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": model_version,
        "endpoint": endpoint,
        "prediction": prediction,
        "confidence": confidence,
        "latency_ms": round(float(latency_ms), 3),
    }
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")