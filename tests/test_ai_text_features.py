"""Tests for the separate AI-written review signal (ai_text_features.py)."""

from __future__ import annotations

import math
import sqlite3

import pytest

import ai_text_features as ai
import reviewer_features as rf


@pytest.mark.parametrize(
    ("probability", "expected"),
    [
        (0.0, "human"),
        (0.3499, "human"),
        (0.35, "mixed"),
        (0.5, "mixed"),
        (0.6499, "mixed"),
        (0.65, "ai"),
        (1.0, "ai"),
    ],
)
def test_ai_band_thresholds(probability, expected):
    band, label = ai.ai_band(probability)
    assert band == expected
    assert label == ai.AI_BAND_LABELS[expected]


def test_style_features_are_finite_and_interpretable():
    feats = ai.style_features(
        "OMG this hotel is AMAZING!!! The room wasn't clean... The staff didn't "
        "help, and it's $120 per night. Would I return? No way!"
    )
    assert list(feats) == list(ai.STYLE_FEATURE_NAMES)
    assert all(math.isfinite(v) for v in feats.values())
    assert feats["exclam_per_100w"] > 0
    assert feats["question_per_100w"] > 0
    assert feats["ellipsis_per_100w"] > 0
    assert feats["allcaps_words_rate"] > 0
    assert feats["contraction_per_100w"] > 0
    assert feats["digit_per_100w"] > 0
    assert 0.0 <= feats["ttr"] <= 1.0


def test_style_extractor_shape_and_names():
    ext = ai.StyleFeatureExtractor()
    texts = ["First review. It has two sentences.", "Short but fine review here!"]
    matrix = ext.fit_transform(texts)
    assert matrix.shape == (2, len(ai.STYLE_FEATURE_NAMES))
    names = ext.get_feature_names_out()
    assert list(names) == list(ai.STYLE_FEATURE_NAMES)


def test_ngram_surprisal_transform_is_finite():
    lm = ai.NGramSurprisal(human_only=False)
    X = [
        "I stayed two nights and the room was clean and quiet.",
        "Breakfast was fine and the staff were helpful.",
        "The lift was slow but the location was handy.",
    ]
    out = lm.fit_transform(X)
    assert out.shape == (3, len(ai.LM_FEATURE_NAMES))
    assert all(math.isfinite(float(v)) for v in out.ravel())
    assert float(out[:, 0].min()) > 0.0


def test_readable_ai_features_dedupes_and_ranks_by_strength():
    feats = [
        {"feature": "great hotel", "kind": "word", "contribution": 0.5, "direction": "ai"},
        {"feature": "great hotel", "kind": "word", "contribution": -1.2, "direction": "human"},
        {"feature": "hotel", "kind": "word", "contribution": 0.3, "direction": "ai"},
        {"feature": "the", "kind": "word", "contribution": 0.9, "direction": "ai"},
        {"feature": "AI-cliche phrases", "kind": "style", "contribution": 2.0, "direction": "ai"},
    ]
    readable = ai.readable_ai_features(feats, limit=10)
    labels = [r["feature"] for r in readable]
    assert labels[0] == "AI-cliche phrases"
    assert "great hotel" in labels and "the" not in labels
    chosen = [r for r in readable if r["feature"] == "great hotel"][0]
    assert chosen["contribution"] == -1.2


def test_pick_ai_signals_includes_primary_and_opposite():
    feats = [
        {"feature": "great hotel", "kind": "word", "contribution": 1.0, "direction": "ai"},
        {"feature": "breakfast", "kind": "word", "contribution": 0.8, "direction": "ai"},
        {"feature": "parking", "kind": "word", "contribution": -0.4, "direction": "human"},
    ]
    picked = ai.pick_ai_signals(feats, "ai")
    directions = {p["direction"] for p in picked}
    assert directions == {"ai", "human"}
    assert picked[0]["direction"] == "ai"


def test_highlight_ai_review_highlights_and_escapes_html():
    text = "<script>alert(1)</script> Nestled in the heart of the city, a fine stay."
    feats = [
        {"feature": "nestled in the heart of", "raw_feature": "nestled in the heart of",
         "kind": "word", "contribution": 1.5, "direction": "ai"},
    ]
    html_text, count = ai.highlight_ai_review(text, feats)
    assert count == 1
    assert '<span class="hl-ai">Nestled in the heart of</span>' in html_text
    assert "<script>" not in html_text
    assert "&lt;script&gt;" in html_text


def test_highlight_ai_review_style_cliche_phrase():
    text = "Nestled in the heart of the city, this hotel is a hidden gem."
    feats = [
        {"feature": "AI-cliche phrases", "raw_feature": "ai_phrase_per_100w",
         "kind": "style", "contribution": 2.1, "direction": "ai"},
    ]
    html_text, count = ai.highlight_ai_review(text, feats)
    assert count >= 1
    assert 'class="hl-ai"' in html_text


def test_ai_html_builders_escape_and_render():
    gauge = ai.ai_gauge_html(0.7)
    assert "left:70.0%" in gauge
    assert "AI-generated" in gauge

    bars = ai.ai_signal_bars_html(
        [
            {"feature": "AI-cliche phrases", "contribution": 2.5, "direction": "ai"},
            {"feature": "personal pronouns", "contribution": -0.4, "direction": "human"},
        ]
    )
    assert "fr-sig-bar ai" in bars
    assert "fr-sig-bar human" in bars

    heat = ai.sentence_heatmap_html(
        [
            {"sentence": "<b>Hello</b>", "probability_ai": 0.9, "band": "ai"},
            {"sentence": "Plain sentence.", "probability_ai": 0.1, "band": "human"},
        ]
    )
    assert "&lt;b&gt;Hello&lt;/b&gt;" in heat
    assert "<b>Hello</b>" not in heat
    assert "fr-sent-row ai" in heat
    assert "fr-sent-row human" in heat


@pytest.mark.skipif(not ai.DEFAULT_AI_MODEL.exists(), reason="ai_text.joblib not trained yet")
def test_saved_ai_detector_predicts_and_explains():
    det = ai.AITextDetector()
    ai_text = (
        "Nestled in the heart of the city, this hotel offers a perfect blend of "
        "comfort and convenience. The rooms are meticulously designed, and the staff "
        "go above and beyond to ensure an unforgettable stay. Whether you are "
        "travelling for business or leisure, you will appreciate the vibrant "
        "atmosphere and the wide range of amenities. A truly remarkable experience!"
    )
    pred = det.predict(ai_text)
    assert 0.0 <= pred.probability_ai <= 1.0
    assert pred.band == ai.ai_band(pred.probability_ai)[0]
    assert pred.features, "explanation contributions should not be empty"
    assert all({"feature", "contribution", "direction"} <= set(f) for f in pred.features)
    assert pred.sentences and len(pred.sentences) == 4
    assert "ai_phrase_per_100w" in pred.style

    human_text = (
        "Triple A rate with upgrade to view room was less than $200 which also "
        "included breakfast vouchers. Had a great view of river, lake, Wrigley "
        "Bldg. & Tribune Bldg. Most major restaurants, Shopping, Sightseeing "
        "attractions within walking distance. Large room with a very comfortable bed."
    )
    human_pred = det.predict(human_text)
    assert pred.probability_ai > human_pred.probability_ai

    with pytest.raises(ValueError):
        det.predict("   ")


@pytest.mark.skipif(not ai.DEFAULT_AI_MODEL.exists(), reason="ai_text.joblib not trained yet")
def test_saved_ai_detector_keeps_heldout_metrics_honest():
    metrics = ai.load_ai_metrics()
    if not metrics:
        pytest.skip("ai_metrics.json missing")
    overall = metrics["heldout"]["overall_at_0.50"]
    assert 0.85 <= overall["f1_ai"] <= 0.97
    assert overall["n"] == metrics["split"]["n_test"]
    assert metrics["bands"]["human_below"] == ai.AI_HUMAN_BELOW
    assert metrics["bands"]["ai_from"] == ai.AI_AI_FROM
    # External stress test is reported and is intentionally not perfect.
    assert "maide_up_english" in metrics["robustness"]
    assert "lm" not in metrics["model"]["branches"]


# ---------------------------------------------------------------------------
# reviewer_features integration: ai_prob is stored separately
# ---------------------------------------------------------------------------
def test_add_review_stores_ai_prob_without_changing_flag_or_suspicion(tmp_path):
    db = tmp_path / "test.db"
    rf.init_db(db)
    rf.add_review(db, "R-AI", "A review text long enough to store", 0.20, ai_prob=0.99)
    rf.add_review(db, "R-AI", "Another review text to store", 0.80, ai_prob=0.05)

    reviews = rf.get_reviewer_reviews(db, "R-AI")
    assert [r["ai_prob"] for r in reviews] == [0.99, 0.05]
    assert [r["flagged"] for r in reviews] == [0, 1]
    stats = rf.get_reviewer_stats(db, "R-AI")
    assert stats["ai_scored"] == 2
    assert stats["avg_ai"] == pytest.approx((0.99 + 0.05) / 2, abs=1e-4)
    assert stats["avg_fake"] == pytest.approx((0.20 + 0.80) / 2, abs=1e-4)
    assert stats["suspicion"] == pytest.approx((1 + 1) / (2 + 2))


def test_old_database_migrates_and_keeps_rows_with_null_ai_prob(tmp_path):
    db = tmp_path / "old.db"
    conn = sqlite3.connect(db)
    conn.executescript(
        """
        CREATE TABLE reviews (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            reviewer_id TEXT NOT NULL,
            text TEXT NOT NULL,
            p_fake REAL NOT NULL,
            flagged INTEGER NOT NULL,
            created_at TEXT NOT NULL
        );
        INSERT INTO reviews (reviewer_id, text, p_fake, flagged, created_at)
        VALUES ('OLD-1', 'Old saved review', 0.9, 1, '2026-01-01 00:00 UTC');
        """
    )
    conn.commit()
    conn.close()

    rf.init_db(db)
    stats = rf.get_reviewer_stats(db, "OLD-1")
    assert stats["total"] == 1
    assert stats["flagged"] == 1
    assert stats["ai_scored"] == 0
    assert stats["avg_ai"] == 0.0
    old_review = rf.get_reviewer_reviews(db, "OLD-1")[0]
    assert old_review["ai_prob"] is None
    assert "—" in rf.scorecard_html(stats)

    rf.add_review(db, "OLD-1", "New review after migration", 0.1, ai_prob=0.8)
    stats = rf.get_reviewer_stats(db, "OLD-1")
    assert stats["total"] == 2
    assert stats["ai_scored"] == 1
    assert stats["avg_ai"] == pytest.approx(0.8, abs=1e-4)


def test_report_evidence_snapshot_includes_separate_ai_score(tmp_path):
    db = tmp_path / "test.db"
    rf.init_db(db)
    rf.add_review(db, "R-1", "Review one", 0.2, ai_prob=0.7)
    rf.add_review(db, "R-1", "Review two", 0.3, ai_prob=0.9)
    out = rf.create_report(db, "R-1", None, "Other", "test")
    assert out["ok"] is True
    report = rf.list_reports(db)[0]
    assert report["evidence"]["average_ai_score"] == pytest.approx(0.8, abs=1e-4)
    assert report["evidence"]["ai_scored_reviews"] == 2
    card = rf.report_card_html(report)
    assert "avg AI score 0.80" in card


def test_scorecard_and_review_list_show_ai_score_separately(tmp_path):
    db = tmp_path / "test.db"
    rf.init_db(db)
    rf.add_review(db, "R-1", "Review one", 0.9, ai_prob=0.95)
    stats = rf.get_reviewer_stats(db, "R-1")
    card = rf.scorecard_html(stats)
    assert "Avg AI score" in card
    assert "0.95" in card
    reviews = rf.get_reviewer_reviews(db, "R-1")
    listing = rf.review_list_html(reviews)
    assert "P(fake) 0.90" in listing
    assert "AI 0.95" in listing


class _DummyPred:
    def __init__(self, probability_fake, probability_ai):
        self.probability_fake = probability_fake
        self.probability_ai = probability_ai


class _DummyFakeDetector:
    def predict(self, text):
        return _DummyPred(0.8, 0.0)


class _DummyAIDetector:
    def predict(self, text):
        return _DummyPred(0.0, 0.42)


def test_seed_demo_data_accepts_ai_detector(tmp_path):
    db = tmp_path / "demo.db"
    summary = rf.seed_demo_data(db, _DummyFakeDetector(), ai_detector=_DummyAIDetector())
    assert summary["total_added"] == 9
    stats = rf.get_reviewer_stats(db, rf.DEMO_REVIEWER_IDS[0])
    assert stats["ai_scored"] == 5
    assert stats["avg_ai"] == pytest.approx(0.42)
