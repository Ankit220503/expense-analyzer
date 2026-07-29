# Expense Analyzer — AI-Powered Personal Finance Insights

Upload a bank statement (CSV/PDF) → transactions get auto-categorized (rule-based
+ ML fallback) → anomalies get flagged (statistical, per-category) → Claude
generates a plain-English spending digest. A scheduled job sends this digest
monthly.

## Architecture

```
Upload (CSV/PDF)
      │
      ▼
 parser.py  ──► normalizes to (date, description, amount)
      │
      ▼
categorizer.py ──► rule-based keyword match (fast, explainable)
      │                    │ miss
      │                    ▼
      │            TF-IDF + LogisticRegression (ML fallback)
      ▼
  anomaly.py ──► per-category z-score (point anomalies)
      │      └──► monthly trend vs. trailing average (trend anomalies)
      ▼
 SQLite/Postgres (via SQLAlchemy)
      │
      ▼
 insights.py ──► Claude narrates the pre-computed numbers (never does the math itself)
      │
      ▼
 scheduler.py ──► APScheduler cron job, monthly digest per user
```

## 1. Setup (10 minutes)

```bash
cd expense-analyzer
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Train the categorizer model (2 minutes)

```bash
python -m app.train_model
```

This trains a TF-IDF + Logistic Regression classifier on
`app/data/sample_transactions.csv` and saves it to
`app/data/categorizer_model.joblib`. Expand that CSV with more labeled
examples (or your own real transaction history) to improve accuracy —
this is your "resume talking point": show before/after accuracy once you
add more data.

## 3. (Optional) Set your Anthropic API key for LLM insights

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

Without a key, `/insights` still works — it just returns the raw computed
summary instead of a narrated version, so the app never breaks in a demo.

## 4. Run the server

```bash
uvicorn app.main:app --reload
```

Visit **http://localhost:8000/docs** for interactive Swagger UI — this is
the fastest way to test every endpoint without writing a frontend.

## 5. Try it

```bash
# Upload the included sample statement
curl -X POST http://localhost:8000/upload \
  -F "file=@sample_statement.csv"

# See categorized transactions
curl http://localhost:8000/transactions | python3 -m json.tool

# See flagged anomalies
curl http://localhost:8000/anomalies | python3 -m json.tool

# Get the LLM-generated digest
curl http://localhost:8000/insights | python3 -m json.tool
```

## Endpoints

| Method | Path            | Purpose                                          |
|--------|-----------------|---------------------------------------------------|
| POST   | `/upload`       | Upload CSV/PDF statement, parse + categorize + store |
| GET    | `/transactions` | List transactions (filter by category/date/anomaly) |
| GET    | `/anomalies`    | List flagged point + trend anomalies              |
| GET    | `/insights`     | LLM-generated natural language spending digest    |
| GET    | `/health`       | Liveness check                                     |

## What to build next (good "future work" talking points in interviews)

1. **Auth** — currently a stub `user_id` param; swap for real JWT auth (FastAPI has good docs on this) so this is multi-user for real.
2. **Feedback loop** — let users correct a wrong category via a `PATCH /transactions/{id}`, store corrections, periodically retrain the ML model on them. This is the single best "I understand ML in production" story you can tell.
3. **Move the LLM insights call off the request path** — right now `/insights` blocks on a synchronous Claude API call. In a real system you'd generate it async (background task/queue) and let the client poll or use websockets.
4. **Real email delivery** — `scheduler.py` currently logs the digest; wire in SES/SendGrid.
5. **Postgres + pgvector** if you want to extend this into semantic transaction search ("show me anything like a subscription I forgot about").
6. **Frontend dashboard** — a simple React page with a spend-by-category pie chart and an anomaly feed would make this demo far more visual in interviews.

## Talking points for interviews

- **Why rule-based before ML?** Cheaper, instant, 100% explainable, and covers the majority of real-world transactions. ML is reserved for the long tail — mirrors how production categorization/fraud systems are actually built.
- **Why per-category z-scores instead of one global threshold?** A $500 charge is normal for rent, anomalous for coffee. Context-aware thresholds are the difference between a useful anomaly detector and a noisy one.
- **Why does the LLM never do arithmetic?** LLMs are unreliable at exact math. All numbers are computed deterministically in Python; Claude only narrates them. This is a deliberate reliability decision, not an oversight.
- **Why MIN_SAMPLES_FOR_STATS?** With too few transactions, a z-score is statistically meaningless — you'd flag normal variance as an anomaly. Waiting for enough data trades early detection for lower false-positive rate.
