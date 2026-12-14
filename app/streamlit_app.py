"""Streamlit demo UI.

Run from the project root:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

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

PALETTE = {
    "fake": ("#c62828", "#fdecea", "#b71c1c", "Likely fake"),
    "genuine": ("#2e7d32", "#e8f5e9", "#1b5e20", "Looks genuine"),
    "unclear": ("#ef6c00", "#fff4e5", "#e65100", "Not sure"),
    "short": ("#546e7a", "#eceff1", "#37474f", "Too short to judge"),
}

CARD_CSS = """
<style>
.verdict {{
    border-radius: 14px;
    padding: 1.1rem 1.4rem;
    border-left: 8px solid {color};
    background: {bg};
}}
.verdict .headline {{
    font-size: 1.7rem;
    font-weight: 700;
    color: {fg};
    margin: 0;
    line-height: 1.2;
}}
.verdict .prob {{
    font-size: 1rem;
    color: #37474f;
    margin: 0.35rem 0 0 0;
}}
.verdict .note {{
    font-size: 0.92rem;
    color: #546e7a;
    margin: 0.5rem 0 0 0;
}}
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


def verdict_card(kind: str, detail: str, note: str) -> None:
    color, bg, fg, headline = PALETTE[kind]
    st.markdown(CARD_CSS.format(color=color, bg=bg, fg=fg), unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="verdict">
            <p class="headline">{headline}</p>
            <p class="prob">{detail}</p>
            <p class="note">{note}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


st.title("🔍 Fake Review Detection")
st.markdown(
    "Paste a hotel review to see whether it reads like a **genuine customer** "
    "or a **paid promotion**."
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
        verdict_card(
            "short",
            f"Only {word_count} words",
            f"A {word_count}-word review has too little to go on. Add a few "
            "details — what you liked, what you paid, how the service was.",
        )
    else:
        kind = result.band
        fake_pct = round(result.probability_fake * 100)

        if kind == "fake":
            verdict_card(
                "fake",
                f"{fake_pct}% likely to be fake",
                "The wording here matches patterns common in paid or promotional reviews.",
            )
        elif kind == "genuine":
            verdict_card(
                "genuine",
                f"{100 - fake_pct}% likely to be genuine",
                "The wording here reads like a normal customer review.",
            )
        else:
            verdict_card(
                "unclear",
                f"Signals are mixed ({fake_pct}% fake)",
                "This review sits between the two — treat the result as inconclusive.",
            )

        if kind in {"fake", "genuine"}:
            st.subheader("What stood out")
            signals = [
                f
                for f in readable_features(result.top_features)
                if f["direction"] == kind
            ][:4]

            if signals:
                frame = pd.DataFrame(signals)
                frame["strength"] = frame["contribution"].abs()
                bar_colour = "#c62828" if kind == "fake" else "#2e7d32"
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
                    .properties(height=46 * len(frame))
                )
                st.altair_chart(chart, width="stretch")
                st.caption(
                    f"Words that pushed this review towards **{kind}**. "
                    "A longer bar means a stronger signal. The model also weighs "
                    "hundreds of weaker cues."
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
