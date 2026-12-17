"""Bộ lọc nhanh Tầng 1: Isolation Forest (ưu tiên Recall)."""

from __future__ import annotations

from pathlib import Path
from typing import Any


class IsolationForestTier1:
    """Mô hình lọc nhanh điểm ngoại lai ở Tầng 1 (if_tier1.pkl)."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        self.name = "IsolationForest_Tier1"
        self.model_path = Path(model_path) if model_path else Path("ml/saved_models/if_tier1.pkl")
        self.model = None

    def predict_risk(self, features: dict[str, Any]) -> dict[str, Any]:
        """Trả về kết quả sàng lọc nhanh Tầng 1 (pass-through hoặc high-risk)."""
        return {"status": "not_loaded", "model": self.name, "features": features}
