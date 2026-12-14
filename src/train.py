"""Train and evaluate the fake-review classifier.

    py -m src.train --data data/sample_reviews.csv
    py -m src.train --data data/raw/reviews.csv --model models/baseline.joblib
"""

from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

from .config import (
    DEFAULT_MODEL,
    LABEL_COL,
    RANDOM_STATE,
    REPORT_DIR,
    TEXT_COL,
)
from .data import dataset_summary, load_dataset
from .features import clean_text


def build_pipeline(min_df: int = 2, C: float = 4.0) -> Pipeline:
    """TF-IDF (word + character n-grams) -> logistic regression.

    Word n-grams capture phrases ("best hotel ever"); character n-grams catch
    spelling/formatting habits and survive typos. A linear model on sparse
    features is fast, strong on small datasets, and directly explainable.
    """
    word = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=min_df,
        max_df=0.95,
        sublinear_tf=True,
        strip_accents="unicode",
    )
    char = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=min_df,
        sublinear_tf=True,
    )
    features = FeatureUnion(
        [("word", word), ("char", char)],
        transformer_weights={"word": 1.0, "char": 0.7},
    )
    clf = LogisticRegression(
        C=C,
        max_iter=2000,
        class_weight="balanced",
        solver="liblinear",
    )
    return Pipeline([("features", features), ("clf", clf)])


def _jsonable(obj):
    """Make numpy scalars/arrays safe for json.dumps."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def evaluate_predictions(y_true, y_pred, y_prob=None) -> dict:
    out = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_fake": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_fake": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_fake": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    if y_prob is not None and len(set(y_true)) == 2:
        out["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    return out


def _save_confusion_matrix(y_true, y_pred, out_path: Path) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["genuine", "fake"])
    ax.set_yticks([0, 1], ["genuine", "fake"])
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    ax.set_title("Confusion matrix")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return True


def train(
    data_path: str | Path,
    model_path: str | Path = DEFAULT_MODEL,
    *,
    test_size: float = 0.2,
    seed: int = RANDOM_STATE,
    C: float = 4.0,
    report_dir: str | Path | None = None,
    group_by: str | None = None,
) -> dict:
    report_dir = Path(report_dir or REPORT_DIR)
    df = load_dataset(data_path)
    summary = dataset_summary(df)

    print("=" * 62)
    print(f"dataset : {data_path}")
    print(f"samples : {summary['n_samples']}  (fake={summary['n_fake']}, genuine={summary['n_genuine']})")
    print(f"length  : mean {summary['avg_words']} words, median {summary['median_words']}")
    print("=" * 62)

    if df[LABEL_COL].nunique() < 2:
        raise ValueError("Need both fake and genuine examples to train a classifier.")

    X = df[TEXT_COL].map(clean_text)
    y = df[LABEL_COL]

    # Keep vocabulary when the dataset is tiny (smoke tests, quick demos).
    min_df = 2 if len(df) >= 200 else 1
    pipeline = build_pipeline(min_df=min_df, C=C)

    metrics: dict = {"dataset": summary, "config": {"test_size": test_size, "seed": seed, "C": C, "min_df": min_df}}
    headline = "n/a"

    enough_data = len(df) >= 60 and int(y.value_counts().min()) >= 10
    if enough_data:
        groups = df[group_by] if group_by and group_by in df.columns else None

        if groups is not None:
            from sklearn.model_selection import GroupShuffleSplit

            splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
            tr_idx, te_idx = next(splitter.split(X, y, groups))
            X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
            y_tr, y_te = y.iloc[tr_idx], y.iloc[te_idx]
            g_tr = groups.iloc[tr_idx]
            metrics["split"] = f"grouped by '{group_by}' ({g_tr.nunique()} groups in train)"
            print(f"split   : grouped by '{group_by}' -> {g_tr.nunique()} train groups, "
                  f"{groups.iloc[te_idx].nunique()} test groups")
        else:
            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=test_size, stratify=y, random_state=seed
            )
            g_tr = None
            metrics["split"] = "stratified random"

        if groups is not None and g_tr is not None:
            from sklearn.model_selection import GroupKFold

            n_splits = int(min(5, g_tr.nunique()))
            cv = GroupKFold(n_splits=n_splits)
            scores = cross_val_score(
                pipeline, X_tr, y_tr, groups=g_tr, cv=cv, scoring="f1"
            )
        else:
            n_splits = int(min(5, y_tr.value_counts().min()))
            if n_splits >= 2:
                cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
                scores = cross_val_score(pipeline, X_tr, y_tr, cv=cv, scoring="f1")
            else:
                scores = None

        if scores is not None:
            metrics["cv_f1"] = {
                "folds": n_splits,
                "scores": [round(float(s), 4) for s in scores],
                "mean": round(float(scores.mean()), 4),
                "std": round(float(scores.std()), 4),
            }
            print(f"cv f1 ({n_splits}-fold) : {scores.mean():.4f} +/- {scores.std():.4f}")

        pipeline.fit(X_tr, y_tr)
        y_pred = pipeline.predict(X_te)
        y_prob = pipeline.predict_proba(X_te)[:, 1]

        metrics["test"] = evaluate_predictions(y_te, y_pred, y_prob)
        headline = f"{metrics['test']['f1_fake']:.4f}"

        print(f"\nheld-out test set ({len(y_te)} reviews)")
        print(classification_report(y_te, y_pred, target_names=["genuine", "fake"], zero_division=0))
        if _save_confusion_matrix(y_te, y_pred, report_dir / "confusion_matrix.png"):
            print(f"confusion matrix -> {report_dir / 'confusion_matrix.png'}")
    else:
        # Too small for an honest split: fit on everything, warn loudly.
        pipeline.fit(X, y)
        metrics["test"] = evaluate_predictions(y, pipeline.predict(X), pipeline.predict_proba(X)[:, 1])
        metrics["warning"] = (
            "Dataset too small for a held-out test split; reported metrics are "
            "on the training data and are optimistic. Use a real dataset."
        )
        print("WARNING: small dataset - metrics below are training-set only.")

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "pipeline": pipeline,
        "meta": {
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "source": str(data_path),
            "n_samples": int(len(df)),
            "seed": seed,
            "sklearn_version": sklearn.__version__,
            "python": platform.python_version(),
            "headline_f1_fake": headline,
        },
    }
    joblib.dump(bundle, model_path)

    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "metrics.json").write_text(
        json.dumps(_jsonable(metrics), indent=2), encoding="utf-8"
    )

    print(f"\nmodel  -> {model_path}")
    print(f"metrics -> {report_dir / 'metrics.json'}")
    return _jsonable(metrics)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the fake-review detector.")
    parser.add_argument("--data", required=True, help="CSV with 'text' and 'label' columns")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="output .joblib path")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    parser.add_argument("--C", type=float, default=4.0, help="logistic regression inverse regularisation")
    parser.add_argument(
        "--group-by",
        default=None,
        help="column to group on for the split (e.g. 'hotel') to avoid leakage",
    )
    args = parser.parse_args()

    # The quickstart trains on synthetic data. Letting that overwrite the
    # deployed model would silently replace a real model with a smoke test.
    if (
        Path(args.data).name == "sample_reviews.csv"
        and Path(args.model).resolve() == Path(DEFAULT_MODEL).resolve()
    ):
        parser.error(
            "refusing to overwrite the deployed model "
            f"({DEFAULT_MODEL}) with the synthetic smoke-test data.\n"
            "Use a different output path, e.g.:\n"
            "  py -m src.train --data data/sample_reviews.csv --model models/demo.joblib"
        )

    train(
        args.data,
        args.model,
        test_size=args.test_size,
        seed=args.seed,
        C=args.C,
        group_by=args.group_by,
    )


if __name__ == "__main__":
    main()
