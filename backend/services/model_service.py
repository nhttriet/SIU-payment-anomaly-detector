"""Nạp và vận hành pipeline suy luận 2 tầng (Bottleneck Autoencoder / IF + TabNet)."""

from __future__ import annotations

from typing import Any


class ModelService:
    """Điều phối bộ lọc nhanh Tầng 1 (AE / IF) và phân loại chú ý bảng Tầng 2 (TabNet)."""

    def __init__(self, optimal_threshold: float = 0.3062) -> None:
        self.optimal_threshold = optimal_threshold
        self.status = "not_loaded"

    def infer(self, features: dict[str, Any]) -> dict[str, Any]:
        """Chạy suy luận 2 tầng, trả về nhãn nhị phân (0/1) và mặt nạ chú ý đặc trưng TabNet."""
        return {
            "status": self.status,
            "is_anomaly": 0,
            "anomaly_score": 0.0,
            "threshold": self.optimal_threshold,
            "tier_reached": 1,
            "attention_top_features": [],
        }
