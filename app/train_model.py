"""
Trains the ML fallback categorizer.

Run once: python -m app.train_model
Produces app/data/categorizer_model.joblib

In production you'd retrain periodically on your users' manually-corrected
categorizations (i.e. feedback loop: rule miss -> ML guess -> user fixes it
-> that correction becomes next training data).
"""
import os
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "sample_transactions.csv")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "data", "categorizer_model.joblib")


def train():
    df = pd.read_csv(DATA_PATH)

    # NOTE: this sample dataset is tiny (a few rows per category), so a
    # stratified test split isn't viable yet. Once you have real transaction
    # history, switch to train_test_split(..., stratify=df["category"],
    # test_size=0.2) for a proper holdout evaluation.
    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True, min_df=1)),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )
    pipeline.fit(df["description"], df["category"])

    train_acc = pipeline.score(df["description"], df["category"])
    print(f"Train accuracy: {train_acc:.2f} (small demo dataset — expand this for a real holdout eval)")
    print(f"Categories learned: {sorted(df['category'].unique())}")

    joblib.dump(pipeline, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    train()
