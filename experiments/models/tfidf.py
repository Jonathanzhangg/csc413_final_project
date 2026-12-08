"""Unigram TF-IDF logistic regression over the first 256 review tokens."""

import csv
from pathlib import Path

from experiments.data.tokenizer import MAX_TOKENS, tokenize


def load_reviews(path: Path) -> tuple[list[str], list[int]]:
    texts, labels = [], []
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not {"review_text", "label"}.issubset(reader.fieldnames or []):
            raise ValueError(f"{path} must contain review_text and label columns")
        for row in reader:
            text = row["review_text"]
            label = row["label"]
            if not text or not text.strip() or label not in {"0", "1"}:
                raise ValueError(f"{path}, line {reader.line_num}: expected review text and a 0 or 1 label")
            texts.append(text)
            labels.append(int(label))
    if set(labels) != {0, 1}:
        raise ValueError(f"{path} must include reviews from both classes")
    return texts, labels


def review_features(text: str) -> list[str]:
    return tokenize(text)[:MAX_TOKENS]


def build_model():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    return make_pipeline(
        TfidfVectorizer(analyzer=review_features),
        LogisticRegression(solver="lbfgs", C=1.0, max_iter=1000),
    )
