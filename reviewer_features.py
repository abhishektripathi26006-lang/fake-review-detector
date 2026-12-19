"""Reviewer scorecard, reports, validation and glass-UI helpers.

Pure logic + SQLite persistence for the new features. No model code lives here:
the trained TF-IDF + Logistic Regression pipeline is used unchanged from
`src.predict`. Streamlit only calls these helpers and renders their output.
"""

from __future__ import annotations

import csv
import html
import io
import json
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants (shared with the existing app / threshold)
# ---------------------------------------------------------------------------
MIN_WORDS = 10                 # same rule as the existing UI
FAKE_THRESHOLD = 0.70          # same threshold as src/predict.py default
SUSPICION_WATCH = 0.35
SUSPICION_HIGH = 0.60
MIN_REVIEWS_FOR_BAND = 3

REPORT_REASONS = (
    "Paid promotion",
    "Copy-pasted text",
    "Many flagged reviews",
    "Other",
)
REPORT_STATUSES = ("Pending", "Confirmed", "Dismissed")
ADMIN_PIN_FALLBACK = "1234"    # local demo only

DEMO_REVIEWER_IDS = ("SIM-REVIEWER-01", "SIM-REVIEWER-02")
DEMO_REVIEWS: dict[str, list[str]] = {
    "SIM-REVIEWER-01": [
        "OMG this hotel is absolutely perfect!!! The room was the best room I have ever "
        "seen and the staff were amazing. Trust me, you will not regret booking here. "
        "Five stars is not enough!!!",
        "Honestly the greatest stay of my life. Everything was flawless from check in to "
        "check out and the breakfast was incredible. I have never seen a cleaner room. "
        "Book now, you will love it!!!",
        "Let me tell you, this place is truly amazing. The bed was perfect, the view was "
        "perfect and the service was perfect. I am a real customer and I loved every "
        "single second!!!",
        "We stayed three nights in a corner room. The check-in took about ten minutes and "
        "the bathroom fan was noisy all night, though the staff were friendly and "
        "breakfast was fine. Parking was twenty per night.",
        "The room was clean and the location was handy for the station, but the wifi "
        "dropped in the evening and the walls were thin. Overall it was okay for the "
        "price, nothing special.",
    ],
    "SIM-REVIEWER-02": [
        "I stayed at this hotel for a work trip and the room was quiet and clean. The "
        "breakfast had fruit and eggs and the staff at the desk were helpful with "
        "directions. I would stay again.",
        "Check in was quick and our room on the fourth floor was spacious enough for two "
        "people. The bed was comfortable and the shower had good pressure. The only "
        "issue was the lift being slow.",
        "We paid about ninety per night and felt it was fair for the area. The cafe next "
        "door did good coffee and the tram stop was a two minute walk. Housekeeping came "
        "every day.",
        "WOW what an absolutely amazing hotel!!! The best stay ever and the staff were so "
        "friendly and helpful. The room was perfect and the view was wonderful. I would "
        "reccommend this place to anyone!!!",
    ],
}

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS reviews (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    reviewer_id TEXT    NOT NULL,
    text        TEXT    NOT NULL,
    p_fake      REAL    NOT NULL,
    flagged     INTEGER NOT NULL CHECK (flagged IN (0, 1)),
    created_at  TEXT    NOT NULL,
    ai_prob     REAL
);
CREATE TABLE IF NOT EXISTS reports (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    reviewer_id TEXT    NOT NULL,
    review_id   INTEGER,
    reason      TEXT    NOT NULL,
    comment     TEXT    NOT NULL DEFAULT '',
    status      TEXT    NOT NULL DEFAULT 'Pending'
                CHECK (status IN ('Pending', 'Confirmed', 'Dismissed')),
    evidence    TEXT    NOT NULL DEFAULT '{}',
    created_at  TEXT    NOT NULL,
    FOREIGN KEY (review_id) REFERENCES reviews(id)
);
CREATE INDEX IF NOT EXISTS idx_reviews_reviewer ON reviews(reviewer_id);
CREATE INDEX IF NOT EXISTS idx_reports_reviewer ON reports(reviewer_id);
CREATE UNIQUE INDEX IF NOT EXISTS idx_one_pending_report_per_review
    ON reports(review_id) WHERE status = 'Pending';
"""


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------
def default_db_path() -> Path:
    """SQLite file in the project root (override with REVIEWER_DB)."""
    env_path = os.getenv("REVIEWER_DB")
    if env_path:
        return Path(env_path)
    return Path(__file__).resolve().parent / "reviewer.db"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _connect(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(_SCHEMA_SQL)
    # Migration for databases created before the separate AI-written signal:
    # old rows keep ai_prob = NULL and are simply left out of the AI average.
    cols = {row[1] for row in conn.execute("PRAGMA table_info(reviews)")}
    if "ai_prob" not in cols:
        conn.execute("ALTER TABLE reviews ADD COLUMN ai_prob REAL")
        conn.commit()
    return conn


def init_db(db_path: str | Path) -> None:
    """Create tables/indexes if they do not exist yet (and migrate old DBs)."""
    conn = _connect(db_path)
    conn.close()


# ---------------------------------------------------------------------------
# Input validation (empty / too short / non-English)
# ---------------------------------------------------------------------------
_ENGLISH_COMMON = {
    # function words
    "a", "about", "after", "again", "all", "also", "am", "an", "and", "any", "are",
    "as", "at", "back", "be", "because", "been", "before", "being", "both", "but",
    "by", "can", "could", "did", "do", "does", "down", "during", "each", "few",
    "for", "from", "had", "has", "have", "he", "her", "here", "hers", "him", "his",
    "how", "i", "if", "in", "into", "is", "it", "its", "just", "me", "more", "most",
    "my", "no", "not", "now", "of", "off", "on", "once", "one", "only", "or",
    "other", "our", "ours", "out", "over", "own", "same", "she", "should", "so",
    "some", "such", "than", "that", "the", "their", "them", "then", "there", "these",
    "they", "this", "those", "through", "to", "too", "two", "under", "until", "up",
    "us", "very", "was", "we", "were", "what", "when", "where", "which", "while",
    "who", "why", "will", "with", "would", "you", "your", "yours", "because",
    # hotel / review vocabulary so short English reviews are not misread
    "amazing", "awesome", "bad", "bathroom", "bed", "best", "book", "booked",
    "booking", "breakfast", "cafe", "came", "check", "clean", "cleaner", "comfortable",
    "day", "days", "delicious", "desk", "dirty", "disappointing", "excellent", "fair",
    "fantastic", "fine", "floor", "food", "friendly", "gave", "good", "great", "had",
    "helpful", "hotel", "incredible", "issue", "large", "lift", "location", "love",
    "loved", "night", "nights", "nice", "nothing", "okay", "paid", "parking",
    "perfect", "place", "poor", "price", "quiet", "recommend", "recommended",
    "restaurant", "room", "rooms", "service", "shower", "special", "staff", "stay",
    "stayed", "terrible", "time", "trip", "view", "wifi", "wonderful", "work",
    "worst", "worth",
}


def looks_english(text: str) -> bool:
    """Lightweight, dependency-free English check.

    Catches (1) non-Latin scripts, (2) Latin-script foreign languages and
    romanised Hindi by checking how many tokens are common English words.
    It is a heuristic for a friendly warning, not a language detector.
    """
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    latin = sum(1 for c in letters if ord(c) < 128)
    if latin / len(letters) < 0.85:
        return False
    words = re.findall(r"[a-z']+", text.lower())
    if len(words) < 5:
        return False
    hits = sum(1 for w in words if w in _ENGLISH_COMMON)
    return (hits / len(words)) >= 0.15


def validate_review_text(text: str, min_words: int = MIN_WORDS) -> tuple[str, str]:
    """Return (code, friendly_message): ok | empty | short | non_english."""
    clean = (text or "").strip()
    if not clean:
        return "empty", "Please paste a review before analysing."
    count = len(clean.split())
    if count < min_words:
        plural = "word" if count == 1 else "words"
        return (
            "short",
            f"Too short to judge — only {count} {plural}. Add a few more details "
            f"(at least {min_words} words) so the model has enough to go on.",
        )
    if not looks_english(clean):
        return (
            "non_english",
            "This review does not look like English. The model was trained on English "
            "hotel reviews, so it cannot score this reliably.",
        )
    return "ok", ""


# ---------------------------------------------------------------------------
# Readable features + highlighting (moved from the old app, same names)
# ---------------------------------------------------------------------------
STOPWORDS = {
    "a", "about", "after", "all", "also", "am", "an", "and", "any", "are", "as",
    "at", "be", "because", "been", "before", "being", "but", "by", "can",
    "could", "did", "do", "does", "ever", "for", "from", "had", "has", "have",
    "he", "her", "here", "him", "his", "how", "i", "if", "in", "into", "is", "it",
    "its", "just", "me", "more", "most", "my", "no", "not", "of", "on", "one",
    "only", "or", "other", "our", "out", "over", "she", "should", "so", "some",
    "such", "than", "that", "the", "their", "them", "then", "there", "these",
    "they", "this", "those", "through", "to", "too", "up", "us", "very", "was",
    "we", "were", "what", "when", "where", "which", "while", "who", "why",
    "will", "with", "would", "you", "your",
}


def readable_label(feature: str) -> str:
    """Turn a raw model feature into something a person can read."""
    text = feature.strip()
    if text and set(text) <= set("!? "):
        return "exclamation marks" if "!" in text else "question marks"

    words = re.findall(r"[a-z']+", text.lower())
    while words and words[0] in STOPWORDS:
        words.pop(0)
    while words and words[-1] in STOPWORDS:
        words.pop()
    label = " ".join(words)
    if not label or len(label) < 3:
        return ""
    return label


def readable_features(features: list[dict], limit: int = 40) -> list[dict]:
    """Keep the strongest signals that are actually readable, de-duplicated."""
    best: dict[str, dict] = {}
    for item in features:
        label = readable_label(item["feature"])
        if not label:
            continue
        current = best.get(label)
        if current is None or abs(item["contribution"]) > abs(current["contribution"]):
            best[label] = {**item, "feature": label}
    ranked = sorted(best.values(), key=lambda x: abs(x["contribution"]), reverse=True)
    return ranked[:limit]


def highlight_review(text: str, features: list[dict]) -> tuple[str, int]:
    """Wrap signal words in red/green spans. Returns (html, count).

    Only the strongest readable word/phrase features that appear literally in
    the text are highlighted; character-level cues stay in the bars instead.
    """
    labels: dict[str, str] = {}
    for item in readable_features(features, limit=18):
        labels.setdefault(item["feature"], item["direction"])
    if not labels:
        return html.escape(text), 0

    ordered = sorted(labels, key=len, reverse=True)
    pattern = re.compile("|".join(re.escape(label) for label in ordered), re.IGNORECASE)
    parts: list[str] = []
    count = 0
    last = 0
    for match in pattern.finditer(text):
        start, end = match.span()
        before = text[start - 1] if start > 0 else ""
        after = text[end] if end < len(text) else ""
        if (before.isalnum() or before == "'") or (after.isalnum() or after == "'"):
            continue
        parts.append(html.escape(text[last:start]))
        css = "hl-fake" if labels[match.group(0).lower()] == "fake" else "hl-genuine"
        parts.append(f'<span class="{css}">{html.escape(match.group(0))}</span>')
        last = end
        count += 1
    parts.append(html.escape(text[last:]))
    return "".join(parts), count


def pick_signals(features: list[dict], kind: str, max_primary: int = 3,
                 max_opposite: int = 1) -> list[dict]:
    """Pick strong signals for the verdict's direction + at least one opposite."""
    readable = readable_features(features, limit=40)
    if kind in {"fake", "genuine"}:
        primary = [f for f in readable if f["direction"] == kind][:max_primary]
        opposite = [f for f in readable if f["direction"] != kind][:max_opposite]
        picked = primary + opposite
        if not picked:
            picked = readable[: max_primary + max_opposite]
    else:
        picked = readable[: max_primary + max_opposite]
    return sorted(picked, key=lambda f: abs(f["contribution"]), reverse=True)


# ---------------------------------------------------------------------------
# SQLite: reviews + live scorecard statistics
# ---------------------------------------------------------------------------
def suspicion_score(flagged_count: int, total_reviews: int) -> float:
    """(flagged + 1) / (total + 2) — always computed, never stored."""
    return (flagged_count + 1) / (total_reviews + 2)


def scorecard_band(total_reviews: int, suspicion: float) -> tuple[str, str]:
    """Return (label, css_key); band is locked until 3 reviews exist."""
    if total_reviews < MIN_REVIEWS_FOR_BAND:
        return "Not enough data", "insufficient"
    if suspicion < SUSPICION_WATCH:
        return "Normal", "normal"
    if suspicion < SUSPICION_HIGH:
        return "Watch", "watch"
    return "High-risk", "high"


def add_review(db_path: str | Path, reviewer_id: str, text: str, p_fake: float,
               flagged: int | None = None, threshold: float = FAKE_THRESHOLD,
               ai_prob: float | None = None) -> int:
    """Save one review. `ai_prob` is the separate AI-written signal (optional).

    The paid/fake flag is still decided only by `p_fake` vs `threshold`;
    `ai_prob` is stored alongside and never mixed into it.
    """
    reviewer_id = (reviewer_id or "").strip()
    if not reviewer_id:
        raise ValueError("reviewer_id is required to save a review.")
    p_fake = float(p_fake)
    if flagged is None:
        flagged = 1 if p_fake >= threshold else 0
    ai_value = None if ai_prob is None else float(ai_prob)
    conn = _connect(db_path)
    try:
        cur = conn.execute(
            "INSERT INTO reviews (reviewer_id, text, p_fake, flagged, created_at, "
            "ai_prob) VALUES (?, ?, ?, ?, ?, ?)",
            (reviewer_id, str(text), p_fake, int(flagged), _utc_now(), ai_value),
        )
        conn.commit()
        return int(cur.lastrowid)
    finally:
        conn.close()


def get_reviewer_stats(db_path: str | Path, reviewer_id: str) -> dict:
    """Recompute the scorecard from the database every time it is shown."""
    reviewer_id = (reviewer_id or "").strip()
    conn = _connect(db_path)
    try:
        row = conn.execute(
            "SELECT COUNT(*) AS total, COALESCE(SUM(flagged), 0) AS flagged, "
            "COALESCE(AVG(p_fake), 0) AS avg_fake, "
            "COALESCE(AVG(ai_prob), 0) AS avg_ai, "
            "COUNT(ai_prob) AS ai_scored "
            "FROM reviews WHERE reviewer_id = ?",
            (reviewer_id,),
        ).fetchone()
        reports = conn.execute(
            "SELECT COUNT(*) AS n FROM reports WHERE reviewer_id = ?", (reviewer_id,)
        ).fetchone()["n"]
    finally:
        conn.close()

    total = int(row["total"])
    flagged = int(row["flagged"])
    avg_fake = float(row["avg_fake"])
    suspicion = suspicion_score(flagged, total)
    band, band_key = scorecard_band(total, suspicion)
    return {
        "reviewer_id": reviewer_id,
        "total": total,
        "flagged": flagged,
        "avg_fake": avg_fake,
        "avg_ai": float(row["avg_ai"]),
        "ai_scored": int(row["ai_scored"]),
        "suspicion": suspicion,
        "reports": int(reports),
        "band": band,
        "band_key": band_key,
    }


def get_reviewer_reviews(db_path: str | Path, reviewer_id: str) -> list[dict]:
    reviewer_id = (reviewer_id or "").strip()
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            "SELECT id, reviewer_id, text, p_fake, flagged, created_at, ai_prob "
            "FROM reviews WHERE reviewer_id = ? ORDER BY id ASC",
            (reviewer_id,),
        ).fetchall()
    finally:
        conn.close()
    return [dict(r) for r in rows]


def get_latest_review_id(db_path: str | Path, reviewer_id: str) -> int | None:
    conn = _connect(db_path)
    try:
        row = conn.execute(
            "SELECT id FROM reviews WHERE reviewer_id = ? ORDER BY id DESC LIMIT 1",
            ((reviewer_id or "").strip(),),
        ).fetchone()
    finally:
        conn.close()
    return int(row["id"]) if row else None


def list_reviewer_ids(db_path: str | Path) -> list[str]:
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            "SELECT reviewer_id, COUNT(*) AS n FROM reviews GROUP BY reviewer_id "
            "ORDER BY reviewer_id ASC"
        ).fetchall()
    finally:
        conn.close()
    return [str(r["reviewer_id"]) for r in rows]


# ---------------------------------------------------------------------------
# Reports (never block or ban anyone automatically)
# ---------------------------------------------------------------------------
def create_report(db_path: str | Path, reviewer_id: str, review_id: int | None,
                  reason: str, comment: str = "",
                  threshold: float = FAKE_THRESHOLD) -> dict:
    """Save a Pending report with auto-attached evidence.

    Blocks duplicate Pending reports for the same review.
    """
    reviewer_id = (reviewer_id or "").strip()
    reason = (reason or "").strip()
    comment = (comment or "").strip()
    if not reviewer_id:
        return {"ok": False, "duplicate": False, "report_id": None,
                "message": "Enter a reviewer ID before reporting."}
    if not reason:
        return {"ok": False, "duplicate": False, "report_id": None,
                "message": "Choose a reason before submitting the report."}
    if review_id is None:
        review_id = get_latest_review_id(db_path, reviewer_id)
    if review_id is None:
        return {"ok": False, "duplicate": False, "report_id": None,
                "message": "There is no review to attach this report to yet."}

    stats = get_reviewer_stats(db_path, reviewer_id)
    evidence = {
        "flagged_count": stats["flagged"],
        "total_reviews": stats["total"],
        "average_fake_score": round(stats["avg_fake"], 4),
        "suspicion": round(stats["suspicion"], 4),
        "suspicion_band": stats["band"],
        "reported_review_id": review_id,
        "average_ai_score": (round(stats["avg_ai"], 4) if stats.get("ai_scored") else None),
        "ai_scored_reviews": int(stats.get("ai_scored", 0)),
    }

    conn = _connect(db_path)
    try:
        existing = conn.execute(
            "SELECT id FROM reports WHERE review_id = ? AND status = 'Pending' LIMIT 1",
            (review_id,),
        ).fetchone()
        if existing:
            return {"ok": False, "duplicate": True, "report_id": int(existing["id"]),
                    "message": "You already have a pending report for this review — it "
                               "is waiting for the admin. No duplicate was created."}
        try:
            cur = conn.execute(
                "INSERT INTO reports (reviewer_id, review_id, reason, comment, status, "
                "evidence, created_at) VALUES (?, ?, ?, ?, 'Pending', ?, ?)",
                (reviewer_id, int(review_id), reason, comment,
                 json.dumps(evidence), _utc_now()),
            )
            conn.commit()
        except sqlite3.IntegrityError:
            return {"ok": False, "duplicate": True, "report_id": None,
                    "message": "You already have a pending report for this review — it "
                               "is waiting for the admin. No duplicate was created."}
        return {"ok": True, "duplicate": False, "report_id": int(cur.lastrowid),
                "message": f"Report #{int(cur.lastrowid)} submitted for human review. "
                           "Nobody is blocked or banned automatically."}
    finally:
        conn.close()


def list_reports(db_path: str | Path, status: str = "All") -> list[dict]:
    conn = _connect(db_path)
    try:
        if status in REPORT_STATUSES:
            rows = conn.execute(
                "SELECT * FROM reports WHERE status = ? ORDER BY id DESC", (status,)
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM reports ORDER BY id DESC").fetchall()
    finally:
        conn.close()
    out = []
    for r in rows:
        item = dict(r)
        try:
            item["evidence"] = json.loads(item.get("evidence") or "{}")
        except (TypeError, ValueError):
            item["evidence"] = {}
        out.append(item)
    return out


def count_pending_reports(db_path: str | Path) -> int:
    conn = _connect(db_path)
    try:
        row = conn.execute(
            "SELECT COUNT(*) AS n FROM reports WHERE status = 'Pending'"
        ).fetchone()
    finally:
        conn.close()
    return int(row["n"])


def set_report_status(db_path: str | Path, report_id: int, status: str) -> bool:
    """Only changes the status column — no automatic action on the reviewer."""
    if status not in {"Confirmed", "Dismissed"}:
        raise ValueError("status must be 'Confirmed' or 'Dismissed'")
    conn = _connect(db_path)
    try:
        cur = conn.execute(
            "UPDATE reports SET status = ? WHERE id = ?", (status, int(report_id))
        )
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def confirmed_reviewer_ids(db_path: str | Path) -> list[str]:
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            "SELECT DISTINCT reviewer_id FROM reports WHERE status = 'Confirmed' "
            "ORDER BY reviewer_id ASC"
        ).fetchall()
    finally:
        conn.close()
    return [str(r["reviewer_id"]) for r in rows]


def confirmed_ids_to_csv(ids: list[str]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["reviewer_id"])
    for rid in ids:
        writer.writerow([rid])
    return buf.getvalue()


def resolve_admin_pin(secret_pin: str | None = None,
                      env_pin: str | None = None) -> tuple[str, str]:
    """PIN priority: st.secrets -> environment variable -> local demo fallback."""
    if secret_pin not in (None, ""):
        return str(secret_pin), "secrets"
    if env_pin not in (None, ""):
        return str(env_pin), "env"
    return ADMIN_PIN_FALLBACK, "fallback"


# ---------------------------------------------------------------------------
# Demo data (simulated reviewers, anonymous IDs, never real people)
# ---------------------------------------------------------------------------
def seed_demo_data(db_path: str | Path, detector,
                   threshold: float = FAKE_THRESHOLD,
                   ai_detector=None) -> dict:
    """Seed 2 simulated reviewers (5 + 4 reviews). Idempotent per reviewer.

    If an `ai_detector` is passed, its separate AI-written probability is
    stored alongside each review (never mixed into the paid/fake score).
    """
    added: dict[str, int] = {}
    skipped: list[str] = []
    for rid in DEMO_REVIEWER_IDS:
        if get_reviewer_stats(db_path, rid)["total"] > 0:
            skipped.append(rid)
            continue
        count = 0
        for text in DEMO_REVIEWS[rid]:
            pred = detector.predict(text)
            ai_prob = None
            if ai_detector is not None:
                ai_prob = ai_detector.predict(text).probability_ai
            add_review(db_path, rid, text, pred.probability_fake,
                       threshold=threshold, ai_prob=ai_prob)
            count += 1
        added[rid] = count
    return {"added": added, "skipped": skipped,
            "total_added": sum(added.values())}


# ---------------------------------------------------------------------------
# HTML builders (glass theme classes live in app/streamlit_app.py CSS)
# ---------------------------------------------------------------------------
def gauge_html(probability_fake: float) -> str:
    """Horizontal gradient gauge (green -> amber -> red) with P(fake) marker."""
    pct = max(0.0, min(100.0, float(probability_fake) * 100.0))
    return (
        '<div class="fr-gauge">'
        '<div class="fr-gauge-track"><div class="fr-gauge-bar"></div>'
        f'<div class="fr-gauge-marker" style="left:{pct:.1f}%"></div></div>'
        '<div class="fr-gauge-labels">'
        '<span>Genuine</span>'
        '<span>Not sure</span>'
        '<span>Likely fake</span>'
        '</div></div>'
    )


def scorecard_html(stats: dict) -> str:
    rid = html.escape(str(stats["reviewer_id"]))
    band = html.escape(str(stats["band"]))
    key = html.escape(str(stats["band_key"]))
    total = stats["total"]
    hint = ("Band unlocks at 3 reviews." if total < MIN_REVIEWS_FOR_BAND
            else f"Band: {band}.")
    ai_scored = int(stats.get("ai_scored", 0))
    avg_ai = f"{stats['avg_ai']:.2f}" if ai_scored else "—"
    ai_lbl = f"Avg AI score ({ai_scored})" if ai_scored and ai_scored != total \
        else "Avg AI score"
    return (
        '<div class="fr-glass fr-scorecard">'
        '<div class="fr-sc-head">'
        f'<div><div class="fr-label">REVIEWER SCORECARD</div>'
        f'<div class="fr-sc-id">{rid}</div></div>'
        f'<span class="fr-band {key}">{band}</span>'
        '</div>'
        '<div class="fr-stats">'
        f'<div class="fr-stat"><span class="fr-stat-num">{total}</span>'
        '<span class="fr-stat-lbl">Total reviews</span></div>'
        f'<div class="fr-stat"><span class="fr-stat-num">{stats["flagged"]}</span>'
        '<span class="fr-stat-lbl">Flagged (≥ 0.70)</span></div>'
        f'<div class="fr-stat"><span class="fr-stat-num">{stats["avg_fake"]:.2f}</span>'
        '<span class="fr-stat-lbl">Avg fake score</span></div>'
        f'<div class="fr-stat"><span class="fr-stat-num">{avg_ai}</span>'
        f'<span class="fr-stat-lbl">{ai_lbl}</span></div>'
        f'<div class="fr-stat"><span class="fr-stat-num">{stats["suspicion"]:.2f}</span>'
        '<span class="fr-stat-lbl">Suspicion score</span></div>'
        f'<div class="fr-stat"><span class="fr-stat-num">{stats["reports"]}</span>'
        '<span class="fr-stat-lbl">Reports</span></div>'
        '</div>'
        '<div class="fr-sc-foot">Suspicion = (flagged + 1) / (total + 2), recalculated '
        'from the database each time — never stored. Normal &lt; 0.35 · Watch 0.35–0.60 '
        f'· High-risk ≥ 0.60. {html.escape(hint)} The average AI score is a separate '
        'signal and is not mixed into suspicion.</div>'
        '<div class="fr-signal-note">A signal for human review, not a verdict.</div>'
        '</div>'
    )


def history_chart_html(reviews: list[dict]) -> str:
    """One bar per review (fake score) with a dashed line at 70%."""
    if not reviews:
        return ""
    cols = []
    for r in reviews:
        p = max(0.0, min(1.0, float(r["p_fake"])))
        height = max(2.0, p * 100.0)
        css = "flagged" if int(r["flagged"]) else "ok"
        cols.append(
            f'<div class="fr-hist-col" title="Review #{r["id"]} · P(fake) {p:.2f}">'
            '<div class="fr-hist-track">'
            f'<div class="fr-hist-bar {css}" style="height:{height:.1f}%">'
            f'<span class="fr-hist-val">{round(p * 100)}%</span></div></div>'
            f'<div class="fr-hist-lbl">#{r["id"]}</div></div>'
        )
    return (
        '<div class="fr-glass fr-hist-card">'
        '<div class="fr-hist-head"><div class="fr-card-title" style="margin:0">'
        'Review history</div>'
        '<div class="fr-hist-key"><span class="fr-hist-dash"></span>70% threshold</div>'
        '</div>'
        f'<div class="fr-hist-scroll"><div class="fr-hist-cols">{"".join(cols)}</div></div>'
        '<div class="fr-note">Each bar is one review\'s fake score · dashed line marks '
        'the 0.70 decision threshold.</div>'
        '</div>'
    )


def review_list_html(reviews: list[dict]) -> str:
    if not reviews:
        return ""
    items = []
    for r in reversed(reviews):
        flagged = bool(int(r["flagged"]))
        marker = ('<span class="fr-mark flagged">FLAGGED</span>' if flagged
                  else '<span class="fr-mark ok">OK</span>')
        ai_val = r.get("ai_prob")
        ai_txt = f"AI {float(ai_val):.2f}" if ai_val is not None else "AI —"
        items.append(
            '<div class="fr-rev-item">'
            f'<div class="fr-rev-top">{marker}'
            f'<span class="fr-rev-meta">#{r["id"]} · P(fake) {float(r["p_fake"]):.2f}'
            f' · {ai_txt} · {html.escape(str(r["created_at"]))}</span></div>'
            f'<div class="fr-rev-text">{html.escape(str(r["text"]))}</div>'
            '</div>'
        )
    return (
        '<div class="fr-glass fr-rev-list">'
        '<div class="fr-card-title">Reviewer\'s reviews</div>'
        f'{"".join(items)}</div>'
    )


def signal_bars_html(signals: list[dict]) -> str:
    """Horizontal contribution bars with numeric values next to each bar."""
    if not signals:
        return ""
    max_abs = max(abs(float(s["contribution"])) for s in signals) or 1.0
    rows = []
    for s in signals:
        c = float(s["contribution"])
        direction = "fake" if c >= 0 else "genuine"
        width = max(6.0, abs(c) / max_abs * 100.0)
        rows.append(
            '<div class="fr-sig-row">'
            f'<div class="fr-sig-word">{html.escape(str(s["feature"]))}</div>'
            f'<div class="fr-sig-track"><div class="fr-sig-bar {direction}" '
            f'style="width:{width:.1f}%"></div></div>'
            f'<div class="fr-sig-num {direction}">{c:+.2f}</div>'
            '</div>'
        )
    return f'<div class="fr-glass fr-sig-card">{"".join(rows)}</div>'


def report_card_html(report: dict) -> str:
    """Inner content of one admin report card (Streamlit buttons sit below)."""
    ev = report.get("evidence") or {}
    if ev:
        ai_ev = ""
        if "average_ai_score" in ev:
            if ev.get("average_ai_score") is None:
                ai_ev = " · avg AI score n/a"
            else:
                ai_ev = (f" · avg AI score {float(ev['average_ai_score']):.2f}"
                         f" ({int(ev.get('ai_scored_reviews', 0))} scored)")
        ev_text = (
            f"{ev.get('flagged_count', 0)} flagged / {ev.get('total_reviews', 0)} reviews"
            f" · avg fake {float(ev.get('average_fake_score', 0)):.2f}"
            f" · suspicion {float(ev.get('suspicion', 0)):.2f}"
            f" ({html.escape(str(ev.get('suspicion_band', '—')))})"
            f"{ai_ev}"
        )
    else:
        ev_text = "No evidence recorded."
    status = str(report.get("status", "Pending"))
    comment = html.escape(str(report.get("comment") or "")) or "—"
    return (
        '<div class="fr-rep-card">'
        '<div class="fr-rep-head">'
        f'<div class="fr-rep-title">Report #{report["id"]} '
        f'<span class="fr-muted">· Reviewer</span> '
        f'{html.escape(str(report["reviewer_id"]))}</div>'
        f'<span class="fr-status {status.lower()}">{html.escape(status)}</span>'
        '</div>'
        f'<div class="fr-rep-line"><span class="fr-rep-k">Reason</span> '
        f'{html.escape(str(report.get("reason", "")))}</div>'
        f'<div class="fr-rep-line"><span class="fr-rep-k">Comment</span> {comment}</div>'
        f'<div class="fr-rep-line"><span class="fr-rep-k">Evidence attached</span> '
        f'{html.escape(ev_text)}</div>'
        f'<div class="fr-rep-meta">Review #{report.get("review_id")} · created '
        f'{html.escape(str(report.get("created_at", "")))}</div>'
        '</div>'
    )
