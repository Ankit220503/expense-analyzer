from sqlalchemy import Column, Integer, String, Float, Date, Boolean, DateTime, func
from app.database import Base


class Transaction(Base):
    __tablename__ = "transactions"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(String, index=True, default="default_user")  # swap for real auth later
    date = Column(Date, index=True, nullable=False)
    description = Column(String, nullable=False)
    amount = Column(Float, nullable=False)  # positive = expense, negative = credit/income
    category = Column(String, index=True, default="Uncategorized")
    categorized_by = Column(String, default="rule")  # "rule" | "ml" | "manual"
    is_anomaly = Column(Boolean, default=False)
    anomaly_reason = Column(String, nullable=True)
    source_file = Column(String, nullable=True)
    created_at = Column(DateTime, server_default=func.now())
