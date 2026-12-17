"""Điểm khởi chạy dịch vụ FastAPI REST API cho hệ thống phát hiện bất thường thanh toán."""

from fastapi import FastAPI

from backend.routers import logs, predict

app = FastAPI(
    title="Payment Anomaly Detector API",
    description="Kiến trúc học sâu kết hợp 2 tầng (Autoencoder/IF + TabNet Attention) & gắn 3 Sub-tags tuân thủ STR",
    version="1.0.0",
)

app.include_router(predict.router)
app.include_router(logs.router)


@app.get("/")
def read_root() -> dict[str, str]:
    return {"service": "Payment Anomaly Detector API", "status": "ok"}
