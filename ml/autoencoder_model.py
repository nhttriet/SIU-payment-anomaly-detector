"""Bộ lọc nhanh học sâu Tầng 1: Deep Bottleneck Autoencoder trên GPU (ae_tier1.pt)."""

from __future__ import annotations

from pathlib import Path
from typing import Any


class BottleneckAutoencoderTier1:
    """Mô hình Autoencoder học không giám sát trên giao dịch hợp lệ (y=0) ở Tầng 1."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        self.name = "BottleneckAutoencoder_Tier1"
        self.model_path = Path(model_path) if model_path else Path("ml/saved_models/ae_tier1.pt")
        self.model = None

    def score_anomaly(self, features: Any) -> dict[str, Any]:
        """Tính sai số tái tạo MSE làm điểm bất thường sàng lọc nhanh Tầng 1."""
        return {"status": "not_loaded", "model": self.name, "reconstruction_error": None}
