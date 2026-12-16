"""Streamlit demo UI (dark theme, explainable verdict).

Run from the project root:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import html
import os
import re
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

# Allow `streamlit run app/streamlit_app.py` from the project root.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DEFAULT_MODEL  # noqa: E402
from src.predict import FakeReviewDetector  # noqa: E402

st.set_page_config(page_title="Fake Review Detection", page_icon="🔍", layout="centered")

MODEL_PATH = os.getenv("MODEL_PATH", str(DEFAULT_MODEL))

# Below this many words the model has almost no signal, so we refuse to judge.
MIN_WORDS = 10

EXAMPLES = {
    # Both examples are real reviews from the Ott et al. corpus the model was
    # trained on: one that was paid for, one that was not.
    "genuine": (
        "Triple A rate with upgrade to view room was less than $200 which also "
        "included breakfast vouchers. Had a great view of river, lake, Wrigley "
        "Bldg. & Tribune Bldg. Most major restaurants, Shopping, Sightseeing "
        "attractions within walking distance. Large room with a very comfortable bed."
    ),
    "fake": (
        "The stay at the Hilton Chicago definetely felt like a vacation. Sleeping "
        "in that big wonderful bed felt like I was at home! The accommodations and "
        "hotel are beautiful. I especially enjoyed the gym. The staff was friendly "
        "and helpful. I would reccommend this Hotel to anyone who is looking for a "
        "home away from home."
    ),
}

BAND_COLOURS = {
    "fake": "#ff7b72",
    "genuine": "#7ee787",
    "unclear": "#d29922",
    "short": "#8b949e",
}

BASE_CSS = """
<style>
.fr-label { font-size: 0.93rem; font-weight: 600; color: #c9d1d9; margin: 0 0 0.45rem 0; }
.fr-review {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 10px;
    padding: 1.05rem 1.15rem;
    font-size: 1.03rem;
    line-height: 1.7;
    color: #e6edf3;
    min-height: 215px;
}
.fr-review .hl-fake { background: rgba(248, 81, 73, 0.22); color: #ffa198; padding: 1px 3px; border-radius: 4px; }
.fr-review .hl-genuine { background: rgba(63, 185, 80, 0.22); color: #7ee787; padding: 1px 3px; border-radius: 4px; }
.fr-hint { font-size: 0.8rem; color: #8b949e; margin-top: 0.55rem; }
.fr-swatch { display: inline-block; width: 9px; height: 9px; border-radius: 2px; margin: 0 4px 0 0; vertical-align: middle; }
.fr-card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 14px;
    padding: 1.05rem 1.2rem 1.1rem;
}
.fr-card-title { font-size: 1rem; font-weight: 600; color: #e6edf3; margin: 0 0 0.85rem 0; }
.fr-meter-row { display: flex; gap: 20px; align-items: stretch; }
.fr-meter { position: relative; width: 28px; flex: 0 0 28px; margin-left: 8px; height: 250px; }
.fr-meter .band { position: absolute; left: 0; right: 0; }
.fr-meter .b-fake { top: 0; height: 30%; background: #f85149; border-radius: 8px 8px 0 0; }
.fr-meter .b-mid { top: 30%; height: 20%; background: #d29922; }
.fr-meter .b-genuine { top: 50%; height: 50%; background: #3fb950; border-radius: 0 0 8px 8px; }
.fr-marker { position: absolute; left: -8px; right: -8px; border-top: 3px solid #ff7b72; z-index: 2; }
.fr-marker span { position: absolute; left: 42px; top: -11px; font-size: 0.88rem; font-weight: 700;
                  color: #ff7b72; background: #161b22; padding: 0 3px; white-space: nowrap; }
.fr-scale { display: flex; flex-direction: column; justify-content: space-between;
            font-size: 0.8rem; color: #8b949e; height: 250px; flex: 0 0 auto; }
.fr-verdict-col { flex: 1 1 auto; min-width: 0; }
.fr-verdict { font-size: 1.75rem; font-weight: 700; margin: 0.2rem 0 0 0; line-height: 1.15; color: #ff7b72; }
.fr-verdict-sub { font-size: 0.95rem; color: #8b949e; margin: 0.35rem 0 0 0; }
.fr-note { font-size: 0.9rem; color: #8b949e; margin: 0.6rem 0 0 0; }
.fr-legend { display: flex; gap: 14px; flex-wrap: wrap; font-size: 0.86rem; color: #c9d1d9; margin-top: 0.85rem; }
.fr-dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 5px; }
</style>
"""

# The model's raw features are often function words ("the food", "we") or
# character fragments, which mean nothing to a reader. Keep only readable
# words and phrases so the explanation is actually useful.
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


@st.cache_resource(show_spinner=False)
def load_detector(model_path: str) -> FakeReviewDetector:
    return FakeReviewDetector(model_path)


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
    """Wrap the review's signal words in red/green spans. Returns (html, count).

    Only the strongest readable word/phrase features that appear literally in
    the text are highlighted; character-level cues stay in the chart instead.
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


def verdict_markup(kind: str, headline: str, detail: str, note: str,
                   probability: float | None = None) -> str:
    """Confidence card: vertical three-band meter + verdict text."""
    colour = BAND_COLOURS[kind]
    marker = ""
    if probability is not None:
        top = max(0.0, min(100.0, (1.0 - probability) * 100.0))
        marker = (
            f'<div class="fr-marker" style="top:{top:.1f}%;border-top-color:{colour}">'
            f'<span style="color:{colour}">{probability:.2f}</span></div>'
        )
    return (
        '<div class="fr-card">'
        f'<p class="fr-card-title">Confidence</p>'
        '<div class="fr-meter-row">'
        f'<div class="fr-meter"><div class="band b-fake"></div><div class="band b-mid"></div>'
        f'<div class="band b-genuine"></div>{marker}</div>'
        '<div class="fr-scale"><span>1.0</span><span>0.70</span><span>0.50</span><span>0.0</span></div>'
        '<div class="fr-verdict-col">'
        f'<p class="fr-verdict" style="color:{colour}">{headline}</p>'
        f'<p class="fr-verdict-sub">{detail}</p>'
        '<div class="fr-legend">'
        '<span><i class="fr-dot" style="background:#f85149"></i>fake</span>'
        '<span><i class="fr-dot" style="background:#d29922"></i>not sure</span>'
        '<span><i class="fr-dot" style="background:#3fb950"></i>genuine</span>'
        '</div>'
        f'<p class="fr-note">{note}</p>'
        '</div></div></div>'
    )


st.markdown(BASE_CSS, unsafe_allow_html=True)

st.title("🔍 Fake Review Detection")
st.markdown(
    "Paste a hotel review — the words that decided the verdict are highlighted."
)

try:
    detector = load_detector(MODEL_PATH)
except FileNotFoundError as exc:
    st.error(str(exc))
    st.code("streamlit run app/streamlit_app.py", language="powershell")
    st.stop()

if "review" not in st.session_state:
    st.session_state.review = EXAMPLES["genuine"]

left, right = st.columns(2)
with left:
    if st.button("Try a real customer review", width="stretch"):
        st.session_state.review = EXAMPLES["genuine"]
with right:
    if st.button("Try a real paid review", width="stretch"):
        st.session_state.review = EXAMPLES["fake"]

text = st.text_area(
    "Review",
    key="review",
    height=170,
    placeholder="Paste the review you want to check…",
)

word_count = len(text.split())
if word_count < MIN_WORDS:
    st.caption(f"At least {MIN_WORDS} words are needed for a verdict.")


def clear_review() -> None:
    st.session_state.review = ""


analyse_col, clear_col = st.columns([3, 1])
with analyse_col:
    analyse_clicked = st.button(
        "Analyse review",
        type="primary",
        width="stretch",
        disabled=word_count == 0,
    )
with clear_col:
    st.button("Clear", width="stretch", on_click=clear_review)

if analyse_clicked:
    result = detector.predict(text, top_k=25)

    st.divider()

    if word_count < MIN_WORDS:
        st.markdown(
            verdict_markup(
                "short",
                "Too short to judge",
                f"Only {word_count} words",
                f"A {word_count}-word review has too little to go on. Add a few "
                "details — what you liked, what you paid, how the service was.",
            ),
            unsafe_allow_html=True,
        )
    else:
        kind = result.band
        fake_pct = round(result.probability_fake * 100)
        cutoff = result.threshold

        if kind == "fake":
            headline = "Likely fake"
            detail = f"{fake_pct}% likely to be fake · above the {cutoff:.2f} threshold"
            note = "The wording here matches patterns common in paid or promotional reviews."
        elif kind == "genuine":
            headline = "Looks genuine"
            detail = f"{100 - fake_pct}% likely to be genuine · below the 0.50 mark"
            note = "The wording here reads like a normal customer review."
        else:
            headline = "Not sure"
            detail = f"Signals are mixed ({fake_pct}% fake) · between 0.50 and {cutoff:.2f}"
            note = "This review sits between the two — treat the result as inconclusive."

        review_col, panel_col = st.columns([1.05, 1])
        with review_col:
            highlighted, n_hl = highlight_review(text, result.top_features)
            st.markdown(
                '<p class="fr-label">Review — highlighted</p>'
                f'<div class="fr-review">{highlighted}</div>'
                '<div class="fr-hint">'
                '<span class="fr-swatch" style="background:#f85149"></span> pushed towards fake'
                ' &nbsp;·&nbsp; '
                '<span class="fr-swatch" style="background:#3fb950"></span> pushed towards genuine'
                '</div>',
                unsafe_allow_html=True,
            )

        with panel_col:
            st.markdown(
                verdict_markup(kind, headline, detail, note, probability=result.probability_fake),
                unsafe_allow_html=True,
            )

            if kind in {"fake", "genuine"}:
                st.markdown('<p class="fr-label" style="margin-top:0.9rem">Top signals</p>',
                            unsafe_allow_html=True)
                signals = [
                    f
                    for f in readable_features(result.top_features)
                    if f["direction"] == kind
                ][:4]

                if signals:
                    frame = pd.DataFrame(signals)
                    frame["strength"] = frame["contribution"].abs()
                    bar_colour = "#f85149" if kind == "fake" else "#3fb950"
                    chart = (
                        alt.Chart(frame)
                        .mark_bar(cornerRadius=4, color=bar_colour)
                        .encode(
                            x=alt.X(
                                "strength:Q",
                                title=None,
                                axis=alt.Axis(
                                    labels=False, ticks=False, grid=False, domain=False
                                ),
                            ),
                            y=alt.Y("feature:N", sort="-x", title=None),
                            tooltip=[alt.Tooltip("feature:N", title="Word or phrase")],
                        )
                        .properties(height=38 * len(frame))
                    )
                    st.altair_chart(chart, width="stretch")
                    st.caption(
                        "A longer bar means a stronger signal. The model also weighs "
                        "hundreds of weaker cues not shown here."
                    )
                else:
                    st.info(
                        "No single word stood out — the verdict comes from the overall "
                        "writing style rather than one phrase."
                    )
            else:
                st.caption(
                    "Specifics — dates, prices, what worked, what did not — usually move a "
                    "review out of this middle band."
                )

with st.expander("How reliable is this?"):
    st.markdown(
        """
- Trained on 1,600 real hotel reviews (800 genuine, 800 which people were paid to write).
- Correct on about **87%** of reviews it has never seen.
- It judges **writing style only**, not facts. A well-written fake can pass, and an
  unusual genuine review can be flagged.
- Reviews shorter than 10 words are not judged at all — there is too little to go on.
- Treat the result as a hint, not proof. Never act on it alone.
"""
    )
