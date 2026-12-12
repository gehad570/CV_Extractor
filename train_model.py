"""Train the CV-category model and save it as cv_category_model.joblib

Usage:
    pip install datasets scikit-learn pandas joblib
    python train_model.py                       # downloads C0ldSmi1e/resume-dataset
    python train_model.py --csv my_cvs.csv      # CSV with columns category,text (or Category,Resume)
    python train_model.py --model logreg        # svm_title (default) | svm_text | logreg
"""
import argparse
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from model_utils import build_model, make_X


def load(csv):
    if csv:
        df = pd.read_csv(csv).rename(columns={"Category": "category", "Resume": "text"})
    else:
        from datasets import load_dataset
        df = load_dataset("C0ldSmi1e/resume-dataset")["train"].to_pandas()
    return df[["category", "text"]].dropna()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--model", default="svm_title", choices=["svm_title", "svm_text", "logreg"])
    ap.add_argument("--out", default="cv_category_model.joblib")
    a = ap.parse_args()

    df = load(a.csv)
    n = len(df)
    df = df.drop_duplicates("text").reset_index(drop=True)      # no CV may appear twice
    print(f"{n} rows -> {len(df)} unique CVs, {df['category'].nunique()} categories")

    train, dev = train_test_split(df, test_size=0.2, stratify=df["category"], random_state=42)
    model = build_model(a.model).fit(make_X(train), train["category"])
    pred = model.predict(make_X(dev))
    print(f"dev accuracy: {accuracy_score(dev['category'], pred):.3f} | "
          f"macro F1: {f1_score(dev['category'], pred, average='macro'):.3f}")

    final = build_model(a.model).fit(make_X(df), df["category"])  # final model on all data
    joblib.dump(final, a.out, compress=3)
    print("saved ->", a.out)


if __name__ == "__main__":
    main()
