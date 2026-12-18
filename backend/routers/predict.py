"""API dự đoán 2 tầng (Autoencoder/IF + TabNet) kèm Attention Masks & đo thời gian suy luận."""

from __future__ import annotations

import time
from typing import Any

from fastapi import APIRouter

from backend.services.model_service import ModelService
from backend.services.tag_rules import assign_subtags

router = APIRouter(prefix="/predict", tags=["predict"])
model_service = ModelService()


@router.post("")
def predict_transaction(payload: dict[str, Any]) -> dict[str, Any]:
    start = time.perf_counter()
    prediction = model_service.infer(payload)
    subtags = assign_subtags(payload) if prediction.get("is_anomaly") == 1 else []
    latency_ms = round((time.perf_counter() - start) * 1000, 4)
    return {
        **prediction,
        "sub_tags": subtags,
        "inference_time_ms": latency_ms,
    }
