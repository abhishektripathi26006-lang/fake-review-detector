"""Tests for the new reviewer scorecard / report / admin / validation logic.

Run from the project root:  python -m pytest -q
These tests never touch the real reviewer.db (they all use tmp_path).
"""

from __future__ import annotations

import csv
import io
import json
import sqlite3

import pytest

import reviewer_features as rf

LONG_REVIEW = (
    "We stayed three nights in a corner room. The check-in took about ten minutes "
    "and the bathroom fan was noisy all night, though the staff were friendly and "
    "the breakfast was fine and the location was handy for the station."
)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def test_validation_empty_and_whitespace():
    assert rf.validate_review_text("")[0] == "empty"
    assert rf.validate_review_text("   \n\t ")[0] == "empty"


def test_validation_too_short_is_friendly():
    code, message = rf.validate_review_text("Great hotel, very clean room and lovely staff")
    assert code == "short"
    assert "only 8 words" in message
    assert "at least 10 words" in message


def test_validation_one_word_singular():
    code, message = rf.validate_review_text("Amazing")
    assert code == "short"
    assert "only 1 word." in message


def test_validation_ok_for_english_review():
    code, message = rf.validate_review_text(LONG_REVIEW)
    assert code == "ok"
    assert message == ""


@pytest.mark.parametrize(
    "text",
    [
        # Devanagari (Hindi)
        "यह होटल बहुत अच्छा था और कमरा साफ था। स्टाफ भी बहुत अच्छा था और नाश्ता भी अच्छा था।",
        # Romanised Hindi
        "yeh hotel bahut accha tha kamra saaf tha staff bhi bahut accha tha aur khana bhi accha tha maza aaya",
        # Spanish
        "El hotel era muy bonito y la habitacion estaba muy limpia, el personal fue amable y el desayuno delicioso.",
        # Cyrillic
        "Отель был очень чистым, персонал вежливый, завтрак вкусный, рекомендую всем друзьям и семье.",
    ],
)
def test_validation_rejects_non_english(text):
    code, message = rf.validate_review_text(text)
    assert code == "non_english"
    assert "does not look like English" in message


def test_looks_english_on_regular_review():
    assert rf.looks_english(LONG_REVIEW)


def test_validation_custom_min_words():
    assert rf.validate_review_text("This hotel room was clean and quiet", min_words=5)[0] == "ok"


# ---------------------------------------------------------------------------
# Suspicion score and bands
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "flagged,total,expected",
    [(0, 0, 0.5), (0, 1, 1 / 3), (1, 3, 2 / 5), (2, 4, 0.5), (4, 4, 5 / 6)],
)
def test_suspicion_formula(flagged, total, expected):
    assert rf.suspicion_score(flagged, total) == pytest.approx(expected)


def test_scorecard_band_needs_three_reviews():
    assert rf.scorecard_band(0, 0.5) == ("Not enough data", "insufficient")
    assert rf.scorecard_band(2, 0.9) == ("Not enough data", "insufficient")


@pytest.mark.parametrize(
    "suspicion,expected",
    [
        (0.0, ("Normal", "normal")),
        (0.34, ("Normal", "normal")),
        (0.35, ("Watch", "watch")),
        (0.59, ("Watch", "watch")),
        (0.60, ("High-risk", "high")),
        (1.0, ("High-risk", "high")),
    ],
)
def test_scorecard_band_thresholds(suspicion, expected):
    assert rf.scorecard_band(3, suspicion) == expected


# ---------------------------------------------------------------------------
# Reviews table / scorecard stats
# ---------------------------------------------------------------------------
def test_add_review_flags_at_threshold_and_recomputes_stats(tmp_path):
    db = tmp_path / "test.db"
    rf.init_db(db)

    first = rf.add_review(db, "  R-1  ", LONG_REVIEW, 0.70)
    second = rf.add_review(db, "R-1", "Second review text here", 0.6999)
    third = rf.add_review(db, "R-1", "Third review text here", 0.95)
    rf.add_review(db, "R-2", "Another reviewer entirely", 0.1)

    reviews = rf.get_reviewer_reviews(db, "R-1")
    assert [r["id"] for r in reviews] == [first, second, third]
    assert [r["flagged"] for r in reviews] == [1, 0, 1]

    stats = rf.get_reviewer_stats(db, "R-1")
    assert stats["total"] == 3
    assert stats["flagged"] == 2
    assert stats["avg_fake"] == pytest.approx((0.70 + 0.6999 + 0.95) / 3, abs=1e-4)
    assert stats["suspicion"] == pytest.approx((2 + 1) / (3 + 2))
    assert stats["band"] == ("High-risk" if stats["suspicion"] >= 0.60 else "Watch")
    assert stats["reports"] == 0

    # Nothing extra stored: suspicion is derived, and only the documented
    # columns (+ evidence on reports) exist.
    conn = sqlite3.connect(db)
    cols = [row[1] for row in conn.execute("PRAGMA table_info(reviews)")]
    assert cols == ["id", "reviewer_id", "text", "p_fake", "flagged", "created_at", "ai_prob"]
    conn.close()


def test_empty_reviewer_id_not_saved(tmp_path):
    db = tmp_path / "test.db"
    rf.init_db(db)
    with pytest.raises(ValueError):
        rf.add_review(db, "   ", LONG_REVIEW, 0.9)
    assert rf.list_reviewer_ids(db) == []


def test_new_reviewer_has_insufficient_band(tmp_path):
    db = tmp_path / "test.db"
    rf.init_db(db)
    stats = rf.get_reviewer_stats(db, "NEW-ID")
    assert stats["total"] == 0
    assert stats["band"] == "Not enough data"
    rf.add_review(db, "NEW-ID", LONG_REVIEW, 0.9)
    rf.add_review(db, "NEW-ID", LONG_REVIEW, 0.9)
    stats = rf.get_reviewer_stats(db, "NEW-ID")
    assert stats["total"] == 2
    assert stats["band"] == "Not enough data"
    rf.add_review(db, "NEW-ID", LONG_REVIEW, 0.9)
    stats = rf.get_reviewer_stats(db, "NEW-ID")
    assert stats["total"] == 3
    assert stats["band"] == "High-risk"


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------
def test_report_creation_attaches_evidence_and_blocks_duplicate_pending(tmp_path):
    db = tmp_path / "test.db"
    rf.init_db(db)
    first_review_id = rf.add_review(db, "R-1", LONG_REVIEW, 0.8)
    latest_review_id = rf.add_review(db, "R-1", LONG_REVIEW, 0.6)
    dupe = rf.create_report(db, "R-1", first_review_id, "Other", "on older review")
    assert dupe["ok"] is True

    result = rf.create_report(db, "R-1", None, "Paid promotion", "Looks promotional")
    assert result["ok"] is True
    assert result["duplicate"] is False
    # unrelated older review report is separate; confirm cleanup for later assertions
    rf.set_report_status(db, dupe["report_id"], "Dismissed")

    reports = [r for r in rf.list_reports(db) if r["status"] == "Pending"]
    assert len(reports) == 1
    report = reports[0]
    assert report["status"] == "Pending"
    assert report["reviewer_id"] == "R-1"
    assert report["review_id"] == latest_review_id  # attached to latest review
    assert report["reason"] == "Paid promotion"
    assert report["comment"] == "Looks promotional"

    # Evidence is stored as JSON with the snapshot of live stats.
    conn = sqlite3.connect(db)
    raw_evidence = conn.execute("SELECT evidence FROM reports").fetchone()[0]
    conn.close()
    evidence = json.loads(raw_evidence)
    assert evidence["flagged_count"] == 1
    assert evidence["total_reviews"] == 2
    assert evidence["average_fake_score"] == pytest.approx(0.7)
    assert evidence["suspicion"] == pytest.approx((1 + 1) / (2 + 2))
    assert evidence["suspicion_band"] == "Not enough data"

    dup = rf.create_report(db, "R-1", None, "Copy-pasted text", "again")
    assert dup["ok"] is False
    assert dup["duplicate"] is True
    assert "pending report" in dup["message"].lower()
    assert len(rf.list_reports(db, "Pending")) == 1
    assert len(rf.list_reports(db, "Dismissed")) == 1
    assert len(rf.list_reports(db)) == 2
    assert rf.count_pending_reports(db) == 1


def test_report_validation_messages(tmp_path):
    db = tmp_path / "test.db"
    rf.init_db(db)
    assert rf.create_report(db, "", None, "Other")["ok"] is False
    assert rf.create_report(db, "R-1", None, "Other")["ok"] is False  # no review yet
    rf.add_review(db, "R-1", LONG_REVIEW, 0.9)
    missing_reason = rf.create_report(db, "R-1", None, "   ")
    assert missing_reason["ok"] is False
    assert "reason" in missing_reason["message"].lower()


def test_confirm_dismiss_only_updates_status_and_allows_new_pending(tmp_path):
    db = tmp_path / "test.db"
    rf.init_db(db)
    review_id = rf.add_review(db, "R-1", LONG_REVIEW, 0.9)
    first = rf.create_report(db, "R-1", review_id, "Other")
    report_id = first["report_id"]

    assert rf.set_report_status(db, report_id, "Confirmed") is True
    # Only Confirmed / Dismissed are accepted
    with pytest.raises(ValueError):
        rf.set_report_status(db, report_id, "Pending")
    row = rf.list_reports(db, "Confirmed")[0]
    assert row["status"] == "Confirmed"
    assert row["reason"] == "Other"  # content untouched

    # Reviewer is never banned/blocked: they can still be saved and reported again.
    rf.add_review(db, "R-1", LONG_REVIEW, 0.2)
    second = rf.create_report(db, "R-1", review_id, "Many flagged reviews")
    assert second["ok"] is True

    # Confirm/Dismiss filtering
    assert len(rf.list_reports(db, "Pending")) == 1
    rf.set_report_status(db, second["report_id"], "Dismissed")
    assert len(rf.list_reports(db, "Pending")) == 0
    assert len(rf.list_reports(db, "All")) == 2
    assert rf.count_pending_reports(db) == 0
    assert rf.list_reports(db, "All")[0]["id"] == second["report_id"]  # newest first


def test_confirmed_ids_unique_and_csv_export(tmp_path):
    db = tmp_path / "test.db"
    rf.init_db(db)
    r1 = rf.add_review(db, "B-REVIEWER", LONG_REVIEW, 0.9)
    r2 = rf.add_review(db, "B-REVIEWER", LONG_REVIEW, 0.9)
    r3 = rf.add_review(db, "A-REVIEWER", LONG_REVIEW, 0.9)

    one = rf.create_report(db, "B-REVIEWER", r1, "Other")
    two = rf.create_report(db, "B-REVIEWER", r2, "Other")
    three = rf.create_report(db, "A-REVIEWER", r3, "Other")
    rf.set_report_status(db, one["report_id"], "Confirmed")
    rf.set_report_status(db, two["report_id"], "Confirmed")
    rf.set_report_status(db, three["report_id"], "Dismissed")

    ids = rf.confirmed_reviewer_ids(db)
    assert ids == ["B-REVIEWER"]  # distinct + sorted, dismissed excluded

    exported = rf.confirmed_ids_to_csv(ids)
    rows = list(csv.reader(io.StringIO(exported)))
    assert rows == [["reviewer_id"], ["B-REVIEWER"]]


def test_resolve_admin_pin_priority():
    assert rf.resolve_admin_pin("secret", "envpin") == ("secret", "secrets")
    assert rf.resolve_admin_pin(None, "envpin") == ("envpin", "env")
    assert rf.resolve_admin_pin("", "") == ("1234", "fallback")
    assert rf.resolve_admin_pin(None, None) == ("1234", "fallback")


# ---------------------------------------------------------------------------
# Demo data
# ---------------------------------------------------------------------------
class _DummyPrediction:
    def __init__(self, probability_fake: float):
        self.probability_fake = probability_fake


class _DummyDetector:
    def predict(self, text: str, top_k: int = 8, threshold=None):
        return _DummyPrediction(0.9 if "!!!" in text else 0.15)


def test_seed_demo_data_is_labelled_simulated_and_idempotent(tmp_path):
    db = tmp_path / "test.db"
    rf.init_db(db)

    summary = rf.seed_demo_data(db, _DummyDetector())
    assert summary["total_added"] == 9
    assert summary["added"] == {"SIM-REVIEWER-01": 5, "SIM-REVIEWER-02": 4}

    stats1 = rf.get_reviewer_stats(db, "SIM-REVIEWER-01")
    stats2 = rf.get_reviewer_stats(db, "SIM-REVIEWER-02")
    assert stats1["total"] == 5 and stats1["flagged"] >= 1
    assert stats2["total"] == 4 and stats2["flagged"] >= 1

    again = rf.seed_demo_data(db, _DummyDetector())
    assert again["total_added"] == 0
    assert set(again["skipped"]) == set(rf.DEMO_REVIEWER_IDS)
    assert rf.get_reviewer_stats(db, "SIM-REVIEWER-01")["total"] == 5

    # No real names or emails anywhere in the simulated data.
    all_text = " ".join(" ".join(v) for v in rf.DEMO_REVIEWS.values())
    assert "@" not in all_text
    for rid in rf.DEMO_REVIEWER_IDS:
        assert rid.startswith("SIM-")


# ---------------------------------------------------------------------------
# Explanation + HTML helpers
# ---------------------------------------------------------------------------
FEATURES = [
    {"feature": "best", "contribution": 0.42, "direction": "fake"},
    {"feature": "amazing", "contribution": 0.31, "direction": "fake"},
    {"feature": "the best", "contribution": 0.20, "direction": "fake"},
    {"feature": "staff", "contribution": 0.12, "direction": "fake"},
    {"feature": "noisy", "contribution": -0.35, "direction": "genuine"},
    {"feature": "the", "contribution": 0.09, "direction": "fake"},
    {"feature": "xq", "contribution": 0.25, "direction": "fake"},
]


def test_readable_features_and_highlight_use_existing_names():
    readable = rf.readable_features(FEATURES)
    labels = [f["feature"] for f in readable]
    assert labels[0] == "best"  # strongest absolute contribution first
    assert labels[1] == "noisy"
    assert "xq" not in labels  # too short to be a readable signal
    assert "the" not in labels  # stopword-only dropped
    assert "the best" not in labels  # reduced to "best" and de-duplicated
    assert rf.readable_label("!!!") == "exclamation marks"

    markup, count = rf.highlight_review(
        "Amazing stay, best staff ever, but the room was noisy at night.", FEATURES
    )
    assert count == 4
    assert 'class="hl-fake">Amazing</span>' in markup
    assert 'class="hl-fake">best</span>' in markup
    assert 'class="hl-fake">staff</span>' in markup
    assert 'class="hl-genuine">noisy</span>' in markup


def test_pick_signals_includes_at_least_one_opposite_direction():
    fake_signals = rf.pick_signals(FEATURES, "fake")
    assert any(s["direction"] == "fake" for s in fake_signals)
    assert any(s["direction"] == "genuine" for s in fake_signals)
    assert len([s for s in fake_signals if s["direction"] == "fake"]) <= 3


def test_signal_bars_have_numeric_values_and_colours():
    signals = rf.pick_signals(FEATURES, "fake")
    out = rf.signal_bars_html(signals)
    assert "+0.42" in out
    assert "-0.35" in out
    assert 'fr-sig-bar fake' in out and 'fr-sig-bar genuine' in out


def test_html_blocks_escape_user_content(tmp_path):
    db = tmp_path / "test.db"
    rf.init_db(db)
    evil = '<script>alert("x")</script>'
    rf.add_review(db, evil, LONG_REVIEW, 0.8)
    rid = rf.add_review(db, evil, evil * 5, 0.2)
    rf.create_report(db, evil, rid, "Other", "<b>bad</b>")

    stats = rf.get_reviewer_stats(db, evil)
    scorecard = rf.scorecard_html(stats)
    assert "<script>" not in scorecard
    assert "A signal for human review, not a verdict." in scorecard
    assert "Not enough data" not in scorecard or stats["total"] < rf.MIN_REVIEWS_FOR_BAND

    reviews = rf.get_reviewer_reviews(db, evil)
    history = rf.history_chart_html(reviews)
    assert "Review history" in history
    assert 'style="height:' in history
    listing = rf.review_list_html(reviews)
    assert "<script>" not in listing
    assert "&lt;script&gt;" in listing
    assert "FLAGGED" in listing and "OK" in listing

    report_html = rf.report_card_html(rf.list_reports(db)[0])
    assert "<b>bad</b>" not in report_html
    assert "&lt;b&gt;bad&lt;/b&gt;" in report_html
    assert "Pending" in report_html


def test_gauge_html_has_marker_and_band_labels():
    out = rf.gauge_html(0.70)
    assert "left:70.0%" in out
    assert "Genuine" in out and "Not sure" in out and "Likely fake" in out
    assert rf.gauge_html(-1) and "left:0.0%" in rf.gauge_html(-1)
    assert "left:100.0%" in rf.gauge_html(2.0)


def test_history_chart_flagged_vs_ok_colours(tmp_path):
    db = tmp_path / "test.db"
    rf.init_db(db)
    rf.add_review(db, "R", LONG_REVIEW, 0.9)
    rf.add_review(db, "R", LONG_REVIEW, 0.2)
    html_out = rf.history_chart_html(rf.get_reviewer_reviews(db, "R"))
    assert html_out.count("fr-hist-bar flagged") == 1
    assert html_out.count("fr-hist-bar ok") == 1
    assert html_out.count("fr-hist-bar") == 2  # one bar per review
