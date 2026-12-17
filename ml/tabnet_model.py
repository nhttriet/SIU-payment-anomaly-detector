"""Mô hình bảng PyTorch TabNet Tầng 2 (hỗ trợ giải thích qua Attention Masks)."""

from __future__ import annotations

from pathlib import Path
from typing import Any


class TabNetTier2Model:
    """Mô hình học sâu dữ liệu bảng Tầng 2 (tabnet_tier2.zip)."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        self.name = "TabNet_Tier2"
        self.model_path = Path(model_path) if model_path else Path("ml/saved_models/tabnet_tier2.zip")
        self.model = None

    def predict_with_masks(self, features: Any) -> dict[str, Any]:
        """Dự đoán nhị phân (0/1) kèm Attention Masks phục vụ giải thích đặc trưng."""
        return {"status": "not_loaded", "model": self.name, "attention_masks": None}
