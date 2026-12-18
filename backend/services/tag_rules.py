"""Logic rule-based gắn 3 nhãn phụ (Sub-tags: Bot, ATO, STR) cho giao dịch Nhãn 1."""

from __future__ import annotations

from typing import Any


def assign_subtags(features: dict[str, Any]) -> list[dict[str, str]]:
    """Quét 4 nhóm đặc trưng đầu vào để gắn Sub-tags và đề xuất hành động tuân thủ."""
    tags: list[dict[str, str]] = []

    uid_tx_count = float(features.get("uid_tx_count") or 0)
    tx_time_diff = features.get("tx_time_diff")
    uid_unique_devices = float(features.get("uid_unique_devices") or 0)
    amt_ratio_mean = float(features.get("amt_ratio_mean") or 0)
    uid_amt_std = float(features.get("uid_amt_std") or 0)

    if uid_tx_count >= 10 or (tx_time_diff is not None and float(tx_time_diff) <= 5.0):
        tags.append(
            {
                "code": "TAG_1_BOT",
                "label": "Tag 1 — Lạm dụng Bot (Tần suất)",
                "action": "Giới hạn tốc độ yêu cầu (Rate Limiting) + Yêu cầu xác thực bổ sung (OTP).",
            }
        )

    if uid_unique_devices >= 3 or features.get("is_new_device_or_proxy"):
        tags.append(
            {
                "code": "TAG_2_ATO",
                "label": "Tag 2 — Chiếm đoạt TK (ATO)",
                "action": "Vô hiệu hóa phiên xác thực + Tạm giữ giao dịch + Cảnh báo nhóm Bảo mật.",
            }
        )

    if amt_ratio_mean >= 3.0 or uid_amt_std > 0 and float(features.get("TransactionAmt") or 0) > 3 * uid_amt_std:
        tags.append(
            {
                "code": "TAG_3_STR",
                "label": "Tag 3 — Dòng tiền đáng ngờ (AML / STR)",
                "action": (
                    "Tạm khóa chiều ghi nợ + Chuyển hồ sơ cho nhóm Tuân thủ lập "
                    "Báo cáo giao dịch đáng ngờ (STR) theo Luật PCRT 14/2022/QH15."
                ),
            }
        )

    return tags
