"""API truy vấn lịch sử giao dịch & cảnh báo bất thường."""

from fastapi import APIRouter

router = APIRouter(prefix="/logs", tags=["logs"])


@router.get("")
def get_logs() -> dict[str, object]:
    return {"items": [], "total": 0, "status": "ok"}
