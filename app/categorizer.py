"""
Two-tier categorization:
1. Rule-based keyword matching — fast, free, 100% explainable. Handles the
   80% of transactions that are obviously "STARBUCKS" -> Food & Dining.
2. ML fallback (TF-IDF + LogisticRegression) for anything the rules miss,
   with a confidence threshold below which we just say "Uncategorized"
   rather than guess wrong with false confidence.

This mirrors how real fraud/categorization systems are built in industry:
cheap deterministic rules first, ML for the long tail, not ML for everything.
"""
import os
import joblib

MODEL_PATH = os.path.join(os.path.dirname(__file__), "data", "categorizer_model.joblib")
CONFIDENCE_THRESHOLD = 0.35

RULES = {
    "Food & Dining": ["starbucks", "mcdonald", "swiggy", "zomato", "domino", "uber eats", "restaurant", "cafe"],
    "Groceries": ["whole foods", "bigbasket", "walmart", "dmart", "trader joe", "grocery", "supermarket"],
    "Transportation": ["uber", "ola ", "lyft", "shell", "petrol", "gas station", "metro card", "fuel"],
    "Entertainment": ["netflix", "spotify", "prime video", "bookmyshow", "pvr", "cinema"],
    "Shopping": ["amazon.com", "amazon ", "flipkart", "myntra", "ikea", "h and m", "h&m"],
    "Utilities": ["electricity", "water bill", "jio recharge", "airtel", "broadband", "internet bill"],
    "Healthcare": ["pharmacy", "hospital", "clinic", "diagnostic", "dental"],
    "Rent": ["rent payment", "landlord"],
    "Fitness": ["gym", "cult fit", "yoga"],
    "Income": ["salary credit", "freelance payment", "interest credit"],
    "Insurance": ["insurance premium", "lic premium"],
    "Investments": ["mutual fund", "sip", "zerodha", "stock broker"],
    "Cash & ATM": ["atm withdrawal", "cash withdrawal"],
    "Credit Card Payment": ["credit card bill"],
    "Education": ["udemy", "coursera", "school fee", "tuition"],
}

_ml_model = None


def _get_ml_model():
    global _ml_model
    if _ml_model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                "Categorizer model not found. Run: python -m app.train_model"
            )
        _ml_model = joblib.load(MODEL_PATH)
    return _ml_model


def _rule_based_category(description: str) -> str | None:
    desc_lower = description.lower()
    for category, keywords in RULES.items():
        if any(kw in desc_lower for kw in keywords):
            return category
    return None


def categorize(description: str) -> tuple[str, str]:
    """Returns (category, categorized_by) where categorized_by is 'rule' or 'ml'."""
    rule_match = _rule_based_category(description)
    if rule_match:
        return rule_match, "rule"

    model = _get_ml_model()
    probs = model.predict_proba([description])[0]
    best_idx = probs.argmax()
    confidence = probs[best_idx]
    predicted_category = model.classes_[best_idx]

    if confidence >= CONFIDENCE_THRESHOLD:
        return predicted_category, "ml"
    return "Uncategorized", "ml"


def categorize_batch(descriptions: list[str]) -> list[tuple[str, str]]:
    return [categorize(d) for d in descriptions]
