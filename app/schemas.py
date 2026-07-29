from datetime import date, datetime
from pydantic import BaseModel


class TransactionOut(BaseModel):
    id: int
    date: date
    description: str
    amount: float
    category: str
    categorized_by: str
    is_anomaly: bool
    anomaly_reason: str | None = None

    class Config:
        from_attributes = True


class UploadResponse(BaseModel):
    filename: str
    transactions_ingested: int
    point_anomalies_found: int
    trend_anomalies_found: int


class InsightsResponse(BaseModel):
    generated_at: datetime
    insights: str
