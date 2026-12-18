"""Pipeline trích xuất đặc trưng UID (card1 + addr1) & cửa sổ thời gian trượt cho IEEE-CIS."""

from __future__ import annotations

from typing import Any


def build_uid(record: dict[str, Any]) -> str:
    """Tái tạo định danh người dùng UID = card1 + addr1."""
    card1 = record.get("card1", "unknown")
    addr1 = record.get("addr1", "unknown")
    return f"{card1}_{addr1}"


def extract_features(record: dict[str, Any]) -> dict[str, Any]:
    """Trích xuất các trường đại diện và 4 nhóm đặc trưng hành vi cửa sổ trượt."""
    return {
        "TransactionID": record.get("TransactionID"),
        "TransactionDT": record.get("TransactionDT"),
        "TransactionAmt": record.get("TransactionAmt"),
        "UID": record.get("UID") or build_uid(record),
        "tx_time_diff": record.get("tx_time_diff"),
        "uid_tx_count": record.get("uid_tx_count"),
        "uid_unique_devices": record.get("uid_unique_devices"),
        "amt_ratio_mean": record.get("amt_ratio_mean"),
        "uid_amt_std": record.get("uid_amt_std"),
    }
