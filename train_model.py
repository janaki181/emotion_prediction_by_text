"""Train and evaluate the TF-IDF emotion classifier used by the Streamlit app."""

from collections import Counter
from pathlib import Path
import re

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "train.txt"
MODEL_PATH = ROOT / "emotion_tfidf_model.joblib"


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def read_training_data():
    rows = []
    for line in DATA_PATH.read_text(encoding="utf-8").splitlines():
        if ";" not in line:
            continue
        text, label = line.rsplit(";", 1)
        text, label = clean_text(text), label.strip()
        if text and label:
            rows.append((text, label))

    # Remove repeated texts before splitting so an identical input cannot land
    # in both partitions. Keep its first recorded label if annotations differ.
    unique_by_text = {}
    for text, label in rows:
        unique_by_text.setdefault(text, label)
    texts, labels = zip(*unique_by_text.items())
    return list(texts), list(labels)


def make_model() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=150_000,
                    sublinear_tf=True,
                ),
            ),
            ("classifier", LogisticRegression(max_iter=2000)),
        ]
    )


def main():
    texts, labels = read_training_data()
    all_indices = list(range(len(texts)))
    train_indices, validation_indices = train_test_split(
        all_indices,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    training_texts = [texts[i] for i in train_indices]
    training_labels = [labels[i] for i in train_indices]
    validation_texts = [texts[i] for i in validation_indices]
    validation_labels = [labels[i] for i in validation_indices]

    search = GridSearchCV(
        estimator=make_model(),
        param_grid={
            "tfidf__ngram_range": [(1, 1), (1, 2)],
            "classifier__C": [0.5, 1.0, 2.0, 4.0],
            "classifier__class_weight": [None, "balanced"],
        },
        scoring="f1_macro",
        cv=3,
        n_jobs=1,
        verbose=1,
    )
    search.fit(training_texts, training_labels)
    model = search.best_estimator_
    predictions = model.predict(validation_texts)

    # A standalone val.txt in this project duplicates the first 2,000 training
    # examples, so report metrics only on this fresh stratified split.
    print(f"Training examples: {len(train_indices)}; held-out examples: {len(validation_indices)}")
    print(f"Best CV macro F1: {search.best_score_:.4f}")
    print(f"Best parameters: {search.best_params_}")
    print(f"Labels: {dict(Counter(labels))}")
    print(f"Accuracy: {accuracy_score(validation_labels, predictions):.4f}")
    print(f"Macro F1: {f1_score(validation_labels, predictions, average='macro'):.4f}")
    print(classification_report(validation_labels, predictions, digits=4, zero_division=0))

    # Refit on all available examples for the app after measuring held-out quality.
    final_model = make_model().set_params(**search.best_params_)
    final_model.fit(texts, labels)
    joblib.dump(final_model, MODEL_PATH, compress=3)
    print(f"Saved model: {MODEL_PATH}")


if __name__ == "__main__":
    main()
