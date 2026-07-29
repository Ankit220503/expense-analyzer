"""
Turns messy bank statement files into a clean DataFrame with columns:
date (datetime.date), description (str), amount (float, +expense/-credit)

Real bank exports vary wildly in column naming, so this uses fuzzy header
matching rather than hardcoded column names.
"""
import io
import re
import pandas as pd
import pdfplumber
from dateutil import parser as date_parser

DATE_HINTS = ["date", "transaction date", "posted date", "value date"]
DESC_HINTS = ["description", "narration", "particulars", "details", "merchant"]
AMOUNT_HINTS = ["amount", "debit", "withdrawal"]
CREDIT_HINTS = ["credit", "deposit"]


def _find_column(columns, hints):
    cols_lower = {c.lower().strip(): c for c in columns}
    for hint in hints:
        for lower, original in cols_lower.items():
            if hint in lower:
                return original
    return None


def _normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [str(c).strip() for c in df.columns]

    date_col = _find_column(df.columns, DATE_HINTS)
    desc_col = _find_column(df.columns, DESC_HINTS)
    amount_col = _find_column(df.columns, AMOUNT_HINTS)
    credit_col = _find_column(df.columns, CREDIT_HINTS)

    if not date_col or not desc_col:
        raise ValueError(
            f"Could not identify date/description columns. Found columns: {list(df.columns)}"
        )

    out = pd.DataFrame()
    out["date"] = df[date_col].apply(_safe_parse_date)
    out["description"] = df[desc_col].astype(str).str.strip()

    if amount_col and credit_col:
        # separate debit/credit columns: combine into signed amount
        debit = pd.to_numeric(df[amount_col], errors="coerce").fillna(0)
        credit = pd.to_numeric(df[credit_col], errors="coerce").fillna(0)
        out["amount"] = debit - credit
    elif amount_col:
        out["amount"] = pd.to_numeric(
            df[amount_col].astype(str).str.replace(r"[,$₹]", "", regex=True),
            errors="coerce",
        )
    else:
        raise ValueError("Could not identify an amount column.")

    out = out.dropna(subset=["date", "amount"])
    return out.reset_index(drop=True)


def _safe_parse_date(value):
    try:
        return date_parser.parse(str(value), dayfirst=False).date()
    except Exception:
        return None


def parse_csv(file_bytes: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(file_bytes))
    return _normalize_dataframe(df)


def parse_pdf(file_bytes: bytes) -> pd.DataFrame:
    """
    Extracts tables from a PDF bank statement. Falls back to line-by-line
    regex parsing if no clean table is detected (common with scanned/exported PDFs).
    """
    rows = []
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            tables = page.extract_tables()
            for table in tables:
                if not table or len(table) < 2:
                    continue
                header, *body = table
                for row in body:
                    if row and len(row) == len(header):
                        rows.append(dict(zip(header, row)))

    if rows:
        df = pd.DataFrame(rows)
        return _normalize_dataframe(df)

    # Fallback: regex line parsing e.g. "12/03/2026  STARBUCKS COFFEE   -4.50"
    line_pattern = re.compile(
        r"(?P<date>\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\s+(?P<desc>.+?)\s+(?P<amount>-?[\d,]+\.\d{2})$"
    )
    parsed = []
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            for line in text.split("\n"):
                m = line_pattern.search(line.strip())
                if m:
                    parsed.append(
                        {
                            "date": _safe_parse_date(m.group("date")),
                            "description": m.group("desc").strip(),
                            "amount": float(m.group("amount").replace(",", "")),
                        }
                    )
    if not parsed:
        raise ValueError("Could not extract any transactions from this PDF.")
    return pd.DataFrame(parsed).dropna(subset=["date"]).reset_index(drop=True)


def parse_statement(filename: str, file_bytes: bytes) -> pd.DataFrame:
    if filename.lower().endswith(".csv"):
        return parse_csv(file_bytes)
    elif filename.lower().endswith(".pdf"):
        return parse_pdf(file_bytes)
    else:
        raise ValueError("Unsupported file type. Upload a .csv or .pdf statement.")
