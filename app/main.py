"""
FastAPI app. Endpoints:
  POST /upload          -> upload CSV/PDF statement, parse+categorize+store+detect anomalies
  GET  /transactions     -> list stored transactions (filterable)
  GET  /anomalies        -> list flagged anomalous transactions + monthly trend flags
  GET  /insights         -> LLM-generated natural-language spending digest
  GET  /health           -> liveness check
"""
from datetime import datetime, date
from fastapi import FastAPI, UploadFile, File, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from sqlalchemy import and_
import pandas as pd

from app.database import Base, engine, get_db
from app import models, schemas
from app.parser import parse_statement
from app.categorizer import categorize
from app.anomaly import flag_point_anomalies, flag_monthly_trend_anomalies
from app.insights import generate_insights
from app.scheduler import start_scheduler

Base.metadata.create_all(bind=engine)

app = FastAPI(title="Expense Analyzer API", version="0.1.0")


@app.on_event("startup")
def on_startup():
    start_scheduler()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/upload", response_model=schemas.UploadResponse)
async def upload_statement(
    file: UploadFile = File(...),
    user_id: str = "default_user",
    db: Session = Depends(get_db),
):
    file_bytes = await file.read()
    try:
        df = parse_statement(file.filename, file_bytes)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    if df.empty:
        raise HTTPException(status_code=400, detail="No transactions found in file.")

    # Categorize every row
    categories, sources = zip(*df["description"].map(categorize))
    df["category"] = categories
    df["categorized_by"] = sources

    # Anomaly detection only makes sense on expenses (positive amounts), not income/credits
    expenses_df = df[df["amount"] > 0].copy()
    flagged = flag_point_anomalies(expenses_df)
    trend_anomalies = flag_monthly_trend_anomalies(expenses_df)

    # merge anomaly flags back onto full df
    df["is_anomaly"] = False
    df["anomaly_reason"] = None
    df.loc[flagged.index, "is_anomaly"] = flagged["is_anomaly"]
    df.loc[flagged.index, "anomaly_reason"] = flagged["anomaly_reason"]

    # Persist
    records = [
        models.Transaction(
            user_id=user_id,
            date=row["date"],
            description=row["description"],
            amount=row["amount"],
            category=row["category"],
            categorized_by=row["categorized_by"],
            is_anomaly=bool(row["is_anomaly"]),
            anomaly_reason=row["anomaly_reason"],
            source_file=file.filename,
        )
        for _, row in df.iterrows()
    ]
    db.bulk_save_objects(records)
    db.commit()

    return schemas.UploadResponse(
        filename=file.filename,
        transactions_ingested=len(records),
        point_anomalies_found=int(df["is_anomaly"].sum()),
        trend_anomalies_found=len(trend_anomalies),
    )


@app.get("/transactions", response_model=list[schemas.TransactionOut])
def list_transactions(
    user_id: str = "default_user",
    category: str | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
    anomalies_only: bool = False,
    db: Session = Depends(get_db),
):
    query = db.query(models.Transaction).filter(models.Transaction.user_id == user_id)
    if category:
        query = query.filter(models.Transaction.category == category)
    if start_date:
        query = query.filter(models.Transaction.date >= start_date)
    if end_date:
        query = query.filter(models.Transaction.date <= end_date)
    if anomalies_only:
        query = query.filter(models.Transaction.is_anomaly == True)
    return query.order_by(models.Transaction.date.desc()).all()


@app.get("/anomalies")
def get_anomalies(user_id: str = "default_user", db: Session = Depends(get_db)):
    point = (
        db.query(models.Transaction)
        .filter(and_(models.Transaction.user_id == user_id, models.Transaction.is_anomaly == True))
        .order_by(models.Transaction.date.desc())
        .all()
    )
    all_expenses = (
        db.query(models.Transaction)
        .filter(and_(models.Transaction.user_id == user_id, models.Transaction.amount > 0))
        .all()
    )
    df = pd.DataFrame(
        [{"date": t.date, "category": t.category, "amount": t.amount} for t in all_expenses]
    )
    trend = flag_monthly_trend_anomalies(df) if not df.empty else []

    return {
        "point_anomalies": [schemas.TransactionOut.model_validate(t) for t in point],
        "trend_anomalies": trend,
    }


@app.get("/insights", response_model=schemas.InsightsResponse)
def get_insights(user_id: str = "default_user", db: Session = Depends(get_db)):
    transactions = db.query(models.Transaction).filter(models.Transaction.user_id == user_id).all()
    if not transactions:
        raise HTTPException(status_code=404, detail="No transactions found. Upload a statement first.")

    df = pd.DataFrame(
        [
            {
                "date": t.date,
                "description": t.description,
                "amount": t.amount,
                "category": t.category,
                "is_anomaly": t.is_anomaly,
            }
            for t in transactions
        ]
    )
    expenses_df = df[df["amount"] > 0]
    trend_anomalies = flag_monthly_trend_anomalies(expenses_df) if not expenses_df.empty else []

    narrative = generate_insights(df, trend_anomalies)
    return schemas.InsightsResponse(generated_at=datetime.utcnow(), insights=narrative)
