"""Train and honestly evaluate the AI-written review detector.

    .venv\\Scripts\\python.exe -X utf8 -m src.train_ai_detector

This script is deliberately separate from `src/train.py` (paid/fake model).
It builds the AI-written signal only and writes:

    models/ai_text.joblib       saved pipeline + metadata (used by the app)
    reports/ai_metrics.json     held-out, ablation and robustness metrics

Data (see `src/prepare_ai_data.py`):
  * human (label 0) : Ott et al. hotel reviews (`data/raw/chotipy.csv`)
  * AI    (label 1) : GPT-3 + Llama hotel reviews (`data/raw/op_spam_ai_reviews.csv`)
  * robustness only : T5-paraphrased GPT-3 reviews, and the external
                      MAiDE-up English set (`data/external/maide_up_english.csv`)

The split is grouped by hotel so test reviews come from hotels the model
never saw, mirroring the paid/fake model's grouped evaluation.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_text_features import (  # noqa: E402
    AI_AI_FROM,
    AI_HUMAN_BELOW,
    DEFAULT_AI_MODEL,
    LM_FEATURE_NAMES,
    NGramSurprisal,
    STYLE_FEATURE_NAMES,
    StyleFeatureExtractor,
)

HUMAN_CSV = ROOT / "data" / "raw" / "chotipy.csv"
AI_CSV = ROOT / "data" / "raw" / "op_spam_ai_reviews.csv"
MAIDE_CSV = ROOT / "data" / "external" / "maide_up_english.csv"
METRICS_PATH = ROOT / "reports" / "ai_metrics.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2
MIN_WORDS = 10
FINAL_C = 8.0
THRESHOLDS = (0.35, 0.50, 0.65)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_training_frame() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (train+test frame, paraphrased robustness frame, MAiDE frame)."""
    human = pd.read_csv(HUMAN_CSV)
    human["label"] = 0
    human["hotel"] = human["hotel"].astype(str).str.strip().str.lower()
    human["sub"] = human["deceptive"].astype(str).str.strip().str.lower()
    human = human[["text", "hotel", "label", "sub"]]

    raw_ai = pd.read_csv(AI_CSV)
    raw_ai["text"] = raw_ai["text"].astype(str)

    para = raw_ai[raw_ai["generator"] == "paraphrased_gpt3"].copy()
    para = para[para["words"] >= MIN_WORDS].drop_duplicates(subset=["text"]).reset_index(drop=True)

    ai = raw_ai[raw_ai["generator"].isin(["gpt3", "llama"]) & (raw_ai["words"] >= MIN_WORDS)].copy()
    ai["hotel"] = ai["hotel"].astype(str).str.strip().str.lower()
    ai["label"] = 1
    ai["sub"] = ai["generator"]
    ai = ai[["text", "hotel", "label", "sub"]]

    main = pd.concat([human, ai], ignore_index=True).drop_duplicates(subset=["text"])
    main = main.reset_index(drop=True)

    maide = pd.read_csv(MAIDE_CSV)
    maide = maide[maide["words"] >= MIN_WORDS].drop_duplicates(subset=["text"]).reset_index(drop=True)
    return main, para, maide


# ---------------------------------------------------------------------------
# Model: word TF-IDF + char TF-IDF + handcrafted style features -> LR
# ---------------------------------------------------------------------------
def build_pipeline(
    branches: tuple[str, ...] = ("word", "char", "style"),
    *,
    C: float = FINAL_C,
    lm_weight: float = 0.3,
    lm_human_only: bool = False,
) -> Pipeline:
    """Linear pipeline whose contributions are exact value x coefficient.

    `word`  : TF-IDF 1-2 grams (phrases / vocabulary)
    `char`  : TF-IDF char_wb 3-5 grams (spelling and formatting habits)
    `style` : 20 handcrafted style features (standardised)
    `lm`    : optional trigram-surprisal ablation branch (NOT in final model)
    """
    word = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True, strip_accents="unicode"
    )
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    style = Pipeline(
        [("extract", StyleFeatureExtractor()), ("scale", StandardScaler())]
    )
    lm = Pipeline(
        [("extract", NGramSurprisal(human_only=lm_human_only)), ("scale", StandardScaler())]
    )

    parts: list[tuple[str, object]] = []
    weights: dict[str, float] = {}
    if "word" in branches:
        parts.append(("word", word))
        weights["word"] = 1.0
    if "char" in branches:
        parts.append(("char", char))
        weights["char"] = 0.7
    if "style" in branches:
        parts.append(("style", style))
        weights["style"] = 1.0
    if "lm" in branches:
        parts.append(("lm", lm))
        weights["lm"] = lm_weight

    features = FeatureUnion(parts, transformer_weights=weights)
    clf = LogisticRegression(
        C=C, max_iter=3000, class_weight="balanced", solver="liblinear"
    )
    return Pipeline([("features", features), ("clf", clf)])


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------
def _rate(probs: np.ndarray, mask: np.ndarray, threshold: float) -> float:
    selected = probs[mask]
    if selected.size == 0:
        return 0.0
    return round(float((selected >= threshold).mean()), 4)


def _threshold_row(probs: np.ndarray, y: np.ndarray, t: float) -> dict:
    pred = (probs >= t).astype(int)
    human = y == 0
    return {
        "threshold": t,
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "precision_ai": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall_ai": round(float(recall_score(y, pred, zero_division=0)), 4),
        "f1_ai": round(float(f1_score(y, pred, zero_division=0)), 4),
        "human_fpr": _rate(probs, human, t),
        "ai_recall": _rate(probs, ~human, t),
    }


def _overall(probs: np.ndarray, y: np.ndarray, t: float = 0.5) -> dict:
    pred = (probs >= t).astype(int)
    out = {
        "n": int(len(y)),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "precision_ai": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall_ai": round(float(recall_score(y, pred, zero_division=0)), 4),
        "f1_ai": round(float(f1_score(y, pred, zero_division=0)), 4),
    }
    if len(set(y.tolist())) == 2:
        out["roc_auc"] = round(float(roc_auc_score(y, probs)), 4)
    return out


def _band(p: float) -> str:
    if p < AI_HUMAN_BELOW:
        return "human"
    if p < AI_AI_FROM:
        return "mixed"
    return "ai"


def _band_counts(probs: np.ndarray, y: np.ndarray) -> dict:
    """How held-out human / AI reviews fall into each probability band."""
    labels = [_band(float(p)) for p in probs]
    return {
        "actual_human": {b: int(sum(1 for l, t in zip(labels, y) if t == 0 and l == b))
                         for b in ("human", "mixed", "ai")},
        "actual_ai": {b: int(sum(1 for l, t in zip(labels, y) if t == 1 and l == b))
                      for b in ("human", "mixed", "ai")},
    }


def evaluate_robustness(pipe: Pipeline, para: pd.DataFrame, maide: pd.DataFrame) -> dict:
    out: dict = {}
    if len(para):
        pp = pipe.predict_proba(para["text"])[:, 1]
        out["paraphrased_gpt3"] = {
            "n": int(len(para)),
            "median_probability_ai": round(float(np.median(pp)), 4),
            "recall_at": {f"{t:.2f}": _rate(pp, np.ones(len(pp), dtype=bool), t)
                          for t in THRESHOLDS},
            "note": "T5-paraphrased GPT-3 reviews from the same 20 hotels — a "
                    "robustness check only, never used for training or split.",
        }
    if len(maide):
        pm = pipe.predict_proba(maide["text"])[:, 1]
        ym = maide["label"].to_numpy()
        real = ym == 0
        gen = ym == 1
        out["maide_up_english"] = {
            "n": int(len(maide)),
            "n_real": int(real.sum()),
            "n_gpt4": int(gen.sum()),
            "accuracy_at_0.50": round(float(accuracy_score(ym, (pm >= 0.5).astype(int))), 4),
            "f1_ai_at_0.50": round(float(f1_score(ym, (pm >= 0.5).astype(int), zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(ym, pm)), 4),
            "real_fpr_at": {f"{t:.2f}": _rate(pm, real, t) for t in (0.35, 0.65)},
            "gpt4_recall_at": {f"{t:.2f}": _rate(pm, gen, t) for t in (0.35, 0.65)},
            "note": "Different source (Booking.com real reviews vs GPT-4 reviews). "
                    "This is a cross-corpus stress test, NOT the operating domain; "
                    "it shows the model does not transfer cleanly to other domains.",
        }
    return out


def _fit_and_score(branches, train, test, C=8.0, **kw) -> tuple[Pipeline, np.ndarray]:
    pipe = build_pipeline(branches, C=C, **kw)
    pipe.fit(train["text"], train["label"].to_numpy())
    probs = pipe.predict_proba(test["text"])[:, 1]
    return pipe, probs


def train(
    model_path: str | Path = DEFAULT_AI_MODEL,
    metrics_path: str | Path = METRICS_PATH,
    *,
    seed: int = RANDOM_STATE,
    test_size: float = TEST_SIZE,
    run_ablation: bool = True,
) -> dict:
    main, para, maide = load_training_frame()

    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr_idx, te_idx = next(splitter.split(main["text"], main["label"], main["hotel"]))
    train = main.iloc[tr_idx].reset_index(drop=True)
    test = main.iloc[te_idx].reset_index(drop=True)
    test_hotels = sorted(test["hotel"].unique().tolist())

    print(f"train: {len(train)} rows / {train['hotel'].nunique()} hotels | "
          f"test: {len(test)} rows / {len(test_hotels)} hotels -> {test_hotels}")

    pipe, probs = _fit_and_score(("word", "char", "style"), train, test, C=FINAL_C)
    y_te = test["label"].to_numpy()
    overall = _overall(probs, y_te)
    print("held-out @0.50:", overall)

    human_mask = y_te == 0
    ai_mask = y_te == 1
    thresholds = [_threshold_row(probs, y_te, t) for t in THRESHOLDS]
    for row in thresholds:
        print("  threshold", row)

    human_sub: dict[str, dict] = {}
    for sub in sorted(test.loc[human_mask, "sub"].unique()):
        mask = human_mask & (test["sub"].to_numpy() == sub)
        human_sub[str(sub)] = {
            "n": int(mask.sum()),
            "fpr_at": {f"{t:.2f}": _rate(probs, mask, t) for t in THRESHOLDS},
        }
    ai_sub: dict[str, dict] = {}
    for sub in sorted(test.loc[ai_mask, "sub"].unique()):
        mask = ai_mask & (test["sub"].to_numpy() == sub)
        ai_sub[str(sub)] = {
            "n": int(mask.sum()),
            "recall_at": {f"{t:.2f}": _rate(probs, mask, t) for t in THRESHOLDS},
        }

    robustness = evaluate_robustness(pipe, para, maide)

    ablation: dict = {}
    if run_ablation:
        variants = [
            ("tfidf_only", ("word", "char"), {}),
            ("style_only", ("style",), {}),
            ("tfidf_plus_style_chosen", ("word", "char", "style"), {}),
            ("tfidf_style_plus_lm_rejected", ("word", "char", "style", "lm"),
             {"lm_human_only": False, "lm_weight": 0.3}),
        ]
        for name, branches, kw in variants:
            try:
                _, p = _fit_and_score(branches, train, test, C=FINAL_C, **kw)
                row = {
                    "features": list(branches),
                    "heldout": _overall(p, y_te),
                    "heldout_at_0.65": _threshold_row(p, y_te, 0.65),
                }
                ablation[name] = row
                print(f"ablation {name}: F1 {row['heldout']['f1_ai']} AUC {row['heldout'].get('roc_auc')} "
                      f"FPR@.65 {row['heldout_at_0.65']['human_fpr']}")
            except Exception as exc:  # keep partial report usable
                ablation[name] = {"error": str(exc)}

    n_features = None
    try:
        names = pipe.named_steps["features"].get_feature_names_out()
        n_features = int(len(names))
        by_prefix: dict[str, int] = {}
        for nm in names:
            prefix = str(nm).split("__", 1)[0]
            by_prefix[prefix] = by_prefix.get(prefix, 0) + 1
    except Exception:
        by_prefix = {}

    metrics = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "n_total_before_split": int(len(main)),
            "n_human": int((main["label"] == 0).sum()),
            "n_ai": int((main["label"] == 1).sum()),
            "ai_generators": main.loc[main["label"] == 1, "sub"].value_counts().to_dict(),
            "human_subtypes": main.loc[main["label"] == 0, "sub"].value_counts().to_dict(),
            "hotels": int(main["hotel"].nunique()),
            "human_source": "Ott et al. hotel reviews (data/raw/chotipy.csv)",
            "ai_source": "dbuscaldi/op_spam_AI (GPT-3 + Llama completions, CC BY-NC-SA 3.0)",
        },
        "split": {
            "method": "GroupShuffleSplit by hotel (unseen hotels in test)",
            "seed": seed,
            "test_size": test_size,
            "n_train": int(len(train)),
            "n_test": int(len(test)),
            "train_hotels": int(train["hotel"].nunique()),
            "test_hotels": test_hotels,
        },
        "model": {
            "type": "FeatureUnion(word TF-IDF + char_wb TF-IDF + 20 style features) -> LogisticRegression",
            "C": FINAL_C,
            "class_weight": "balanced",
            "branches": ["word TF-IDF (1,2)", "char_wb TF-IDF (3,5)", "style (20 features, StandardScaler)"],
            "transformer_weights": {"word": 1.0, "char": 0.7, "style": 1.0},
            "n_features": n_features,
            "features_by_branch": by_prefix,
            "style_features": list(STYLE_FEATURE_NAMES),
            "lm_features_not_used": list(LM_FEATURE_NAMES),
        },
        "bands": {
            "human_below": AI_HUMAN_BELOW,
            "ai_from": AI_AI_FROM,
            "note": "P(AI) < 0.35 human-written · 0.35–0.65 mixed · >= 0.65 likely AI-generated",
        },
        "heldout": {
            "overall_at_0.50": overall,
            "thresholds": thresholds,
            "band_counts": _band_counts(probs, y_te),
            "human_subgroups_fpr": human_sub,
            "ai_subgroups_recall": ai_sub,
        },
        "robustness": robustness,
        "ablation": ablation,
        "notes": [
            "AI-written signal only; it is never combined with the paid/fake model.",
            "Trained on GPT-3 + Llama hotel reviews; it may miss other LLMs or "
            "human-edited AI text, and it can mistake polished human writing for AI.",
            "MAiDE-up English (Booking.com real vs GPT-4) is a different domain and "
            "is reported only as a cross-corpus stress test.",
            "The trigram surprisal branch was dropped: its scores depend heavily on "
            "hotel vocabulary overlap and did not generalise to unseen hotels.",
        ],
    }

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "pipeline": pipe,
        "meta": {
            "trained_at": metrics["generated_at"],
            "n_train": int(len(train)),
            "n_test": int(len(test)),
            "test_hotels": test_hotels,
            "seed": seed,
            "C": FINAL_C,
            "sklearn_version": sklearn.__version__,
            "python": platform.python_version(),
            "human_below": AI_HUMAN_BELOW,
            "ai_from": AI_AI_FROM,
            "heldout_f1_at_0.50": overall["f1_ai"],
            "heldout_auc": overall.get("roc_auc"),
        },
    }
    joblib.dump(bundle, model_path)

    metrics_path = Path(metrics_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"model   -> {model_path}")
    print(f"metrics -> {metrics_path}")
    print("robustness:", json.dumps(robustness, indent=2))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the AI-written review detector.")
    parser.add_argument("--model", default=str(DEFAULT_AI_MODEL))
    parser.add_argument("--metrics", default=str(METRICS_PATH))
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    parser.add_argument("--no-ablation", action="store_true")
    args = parser.parse_args()
    train(args.model, args.metrics, seed=args.seed, run_ablation=not args.no_ablation)


if __name__ == "__main__":
    main()
