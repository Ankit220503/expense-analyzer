"""
Runs a monthly job that generates an insights digest for every user and
"sends" it (stubbed as a log line / file write — swap in SMTP or an
email API like SES/SendGrid for the real version).

In production you'd move this out of the web process into a separate
worker (cron job, Celery beat, or a cloud scheduler hitting an internal
endpoint) so a slow LLM call never blocks API request threads. It's kept
in-process here for the 24-hour build, with a note on how to graduate it.
"""
import logging
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger

logger = logging.getLogger("scheduler")
_scheduler = None


def send_monthly_digests():
    """Iterates over all users and sends them their insights digest."""
    from app.database import SessionLocal
    from app import models
    from app.insights import generate_insights
    from app.anomaly import flag_monthly_trend_anomalies
    import pandas as pd

    db = SessionLocal()
    try:
        user_ids = [row[0] for row in db.query(models.Transaction.user_id).distinct()]
        for user_id in user_ids:
            transactions = db.query(models.Transaction).filter(models.Transaction.user_id == user_id).all()
            if not transactions:
                continue
            df = pd.DataFrame(
                [
                    {"date": t.date, "description": t.description, "amount": t.amount, "category": t.category}
                    for t in transactions
                ]
            )
            expenses_df = df[df["amount"] > 0]
            trend = flag_monthly_trend_anomalies(expenses_df) if not expenses_df.empty else []
            digest = generate_insights(df, trend)

            # STUB: replace with real email send (SES/SendGrid) in production
            logger.info(f"[MONTHLY DIGEST] user={user_id}\n{digest}\n")
    finally:
        db.close()


def start_scheduler():
    global _scheduler
    if _scheduler is not None:
        return _scheduler
    _scheduler = BackgroundScheduler()
    # Runs at 08:00 on the 1st of every month. For local testing, change to
    # CronTrigger(second=0) to fire every minute and watch it work.
    _scheduler.add_job(send_monthly_digests, CronTrigger(day=1, hour=8, minute=0))
    _scheduler.start()
    logger.info("Scheduler started: monthly digest job registered.")
    return _scheduler
