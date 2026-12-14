"""Smoke tests for the pipeline. Run: py -m pytest -q"""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import LABEL_COL, TEXT_COL
from src.data import load_dataset, normalise_label
from src.features import clean_text, stylometrics
from src.predict import FakeReviewDetector, band_for
from src.sample_data import build_dataframe
from src.train import train


@pytest.mark.parametrize(
    "raw,expected",
    [("deceptive", 1), ("CG", 1), ("fake", 1), (1, 1), ("truthful", 0), ("OR", 0), (0, 0)],
)
def test_label_aliases(raw, expected):
    assert normalise_label(raw) == expected


def test_unknown_label_rejected(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"text": ["hello there", "another one"], "label": ["weird", "fake"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Unrecognised label"):
        load_dataset(path)


def test_clean_text_strips_urls_and_case():
    out = clean_text("  BEST stay https://example.com !!!  ")
    assert "example.com" not in out
    assert out.startswith("best")
    assert "!!!" in out  # punctuation preserved on purpose


def test_stylometrics_ranges():
    feats = stylometrics("AMAZING!!!! I loved it!!!")
    assert feats["exclamations"] == 7
    assert 0.0 < feats["caps_ratio"] <= 1.0
    assert feats["words"] == 4


@pytest.mark.parametrize(
    "prob,threshold,expected",
    [
        (0.20, 0.70, "genuine"),
        (0.49, 0.70, "genuine"),
        (0.50, 0.70, "unclear"),
        (0.69, 0.70, "unclear"),
        (0.70, 0.70, "fake"),
        (0.95, 0.70, "fake"),
        # A lower threshold collapses the "unclear" band instead of breaking.
        (0.45, 0.40, "fake"),
    ],
)
def test_verdict_bands(prob, threshold, expected):
    assert band_for(prob, threshold) == expected


def test_train_and_predict_roundtrip(tmp_path):
    df = build_dataframe(n_per_class=40, seed=7)
    data_path = tmp_path / "reviews.csv"
    model_path = tmp_path / "model.joblib"
    df.to_csv(data_path, index=False)

    metrics = train(data_path, model_path, test_size=0.25, seed=7, report_dir=tmp_path)
    assert model_path.exists()
    assert metrics["test"]["accuracy"] > 0.7

    detector = FakeReviewDetector(model_path)
    pred = detector.predict("Absolutely the BEST place ever!!! Five stars is not enough!!!")
    assert pred.label in {"fake", "genuine"}
    assert 0.0 <= pred.probability_fake <= 1.0
    assert pred.top_features  # explanation is non-empty
    assert df[LABEL_COL].isin([0, 1]).all()
    assert df[TEXT_COL].str.len().gt(0).all()
