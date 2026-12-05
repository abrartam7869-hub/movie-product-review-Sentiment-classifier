"""
train.py - Train and save sentiment classification pipelines.

Loads the IMDb dataset, cleans it, splits it with stratification,
trains Logistic Regression and Multinomial Naive Bayes inside
sklearn Pipelines (TextPreprocessor → TF-IDF → Classifier),
saves all pipelines and the test split for later evaluation.
"""

import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from preprocess import TextPreprocessor

warnings.filterwarnings("ignore")

# ── Paths ────────────────────────────────────────────────────────────
DATA_PATH = os.path.join("data", "dataset.csv")
MODELS_DIR = "models"
RESULTS_DIR = "results"

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


def load_and_clean_data(path: str) -> pd.DataFrame:
    """Load CSV, inspect, clean, and return a DataFrame."""
    print(f"\n{'='*60}")
    print("STEP 1: Loading and Cleaning Dataset")
    print(f"{'='*60}")

    df = pd.read_csv(path)
    print(f"  Loaded {len(df)} records with columns {df.columns.tolist()}")

    # Missing values
    missing = df.isnull().sum()
    print(f"  Missing values:\n{missing.to_string()}")

    # Duplicates
    n_dup = df.duplicated().sum()
    print(f"  Duplicate rows: {n_dup}")
    if n_dup > 0:
        df = df.drop_duplicates().reset_index(drop=True)
        print(f"  After removing duplicates: {len(df)} records")

    # Remove empty / whitespace-only reviews
    empty_mask = df["review"].str.strip().eq("")
    n_empty = empty_mask.sum()
    if n_empty > 0:
        df = df[~empty_mask].reset_index(drop=True)
        print(f"  Removed {n_empty} empty reviews → {len(df)} records")

    # Class distribution
    print(f"\n  Class distribution:")
    for label, count in df["sentiment"].value_counts().items():
        print(f"    {label}: {count}")

    return df


def encode_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Map string labels to integers: positive→1, negative→0."""
    df = df.copy()
    df["label"] = df["sentiment"].map({"positive": 1, "negative": 0})
    return df


def build_pipeline(classifier, name: str) -> Pipeline:
    """
    Build an sklearn Pipeline:
      TextPreprocessor → TfidfVectorizer → Classifier

    TF-IDF is fitted ONLY when pipeline.fit() is called (on training data).
    """
    return Pipeline(
        [
            ("preprocessor", TextPreprocessor()),
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=10000,
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.95,
                    sublinear_tf=True,
                ),
            ),
            (name, classifier),
        ]
    )


def main():
    # 1. Load & clean
    df = load_and_clean_data(DATA_PATH)
    df = encode_labels(df)

    X = df["review"].to_numpy(dtype=str)
    y = df["label"].to_numpy(dtype=int)

    # 2. Stratified train/test split (80:20)
    print(f"\n{'='*60}")
    print("STEP 2: Splitting Dataset (80/20 stratified)")
    print(f"{'='*60}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"  Training samples: {len(X_train)}")
    print(f"  Testing samples : {len(X_test)}")
    print(f"  Train positive  : {(y_train == 1).sum()}, negative: {(y_train == 0).sum()}")
    print(f"  Test  positive  : {(y_test == 1).sum()}, negative: {(y_test == 0).sum()}")

    # Save test split for evaluate.py
    joblib.dump((X_test, y_test), os.path.join(MODELS_DIR, "test_split.joblib"))

    # 3. Define models
    models = {
        "logistic_regression": LogisticRegression(
            max_iter=1000, C=1.0, solver="lbfgs", random_state=42
        ),
        "naive_bayes": MultinomialNB(alpha=1.0),
    }

    # 4. Train each model
    print(f"\n{'='*60}")
    print("STEP 3: Training Models")
    print(f"{'='*60}")

    for name, clf in models.items():
        print(f"\n  Training {name} ...")
        pipeline = build_pipeline(clf, name)

        t0 = time.time()
        pipeline.fit(X_train, y_train)
        elapsed = time.time() - t0
        print(f"  ✓ {name} trained in {elapsed:.1f}s")

        # Quick train accuracy
        train_acc = pipeline.score(X_train, y_train)
        test_acc = pipeline.score(X_test, y_test)
        print(f"    Train accuracy: {train_acc:.4f}")
        print(f"    Test  accuracy: {test_acc:.4f}")

        # Save pipeline
        path = os.path.join(MODELS_DIR, f"{name}_pipeline.joblib")
        joblib.dump(pipeline, path)
        print(f"    Saved → {path}")

    print(f"\n{'='*60}")
    print("Training complete. Run evaluate.py next.")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
