"""Shared helpers for training (train_model.py) and serving (app.py)."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC


def norm(s: pd.Series) -> pd.Series:
    return s.fillna("").str.lower().str.replace(r"\s+", " ", regex=True)


def make_X(d: pd.DataFrame) -> pd.DataFrame:
    """text = whole CV, title = first 8 words (usually the job title)."""
    first_words = d["text"].fillna("").str.split().str[:8].str.join(" ")
    return pd.DataFrame({"text": norm(d["text"]), "title": norm(first_words)})


def build_model(kind: str = "svm_title"):
    parts = [("text", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2,
                                      max_df=0.9, sublinear_tf=True, max_features=100000), "text")]
    if kind != "svm_text":
        parts.append(("title", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), "title"))
    if kind == "logreg":
        clf = LogisticRegression(max_iter=3000, C=20, class_weight="balanced")
    else:
        clf = LinearSVC(class_weight="balanced", C=0.5)
    return make_pipeline(ColumnTransformer(parts), clf)
