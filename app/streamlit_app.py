"""Streamlit demo UI — glass theme, reviewer scorecard, reports, admin.

Run from the project root:
    streamlit run app/streamlit_app.py

The trained model and prediction code in `src/` are untouched. New persistence
and scorecard/report logic lives in `reviewer_features.py`.
"""

from __future__ import annotations

import html
import os
import sys
from pathlib import Path

import pandas as pd  # noqa: F401  (kept: Altair/pandas stack already installed)
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DEFAULT_MODEL  # noqa: E402
from src.predict import FakeReviewDetector  # noqa: E402
from ai_text_features import (  # noqa: E402
    AI_BAND_NOTES,
    DEFAULT_AI_MODEL,
    AITextDetector,
    ai_gauge_html,
    ai_signal_bars_html,
    highlight_ai_review,
    load_ai_metrics,
    pick_ai_signals,
    sentence_heatmap_html,
)
import reviewer_features as rf  # noqa: E402
from reviewer_features import (  # noqa: E402
    highlight_review,
    readable_features,
    readable_label,
)

st.set_page_config(page_title="Fake Review Detection", page_icon="🔍", layout="wide")

MODEL_PATH = os.getenv("MODEL_PATH", str(DEFAULT_MODEL))
AI_MODEL_PATH = os.getenv("AI_MODEL_PATH", str(DEFAULT_AI_MODEL))
DB_PATH = rf.default_db_path()
MIN_WORDS = rf.MIN_WORDS
AI_METRICS = load_ai_metrics()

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
    # Original AI-style demo text (not from the training data) to show the
    # separate AI-written signal in action.
    "ai_written": (
        "Nestled in the heart of the city, this hotel offers a perfect blend of "
        "comfort and convenience. The rooms are meticulously designed, and the staff "
        "go above and beyond to ensure an unforgettable stay. Whether you are "
        "travelling for business or leisure, you will appreciate the vibrant "
        "atmosphere and the wide range of amenities. A truly remarkable experience!"
    ),
}

BAND_COLOURS = {
    "fake": "#ff7fa5",
    "genuine": "#5ff0e3",
    "unclear": "#ffd166",
    "short": "#b9b3d9",
}


# ---------------------------------------------------------------------------
# Glass UI CSS — injected once
# ---------------------------------------------------------------------------
GLASS_CSS = """
<style>
/* ---------- page background: gradient + soft colour orbs ---------- */
.stApp {
  background:
    radial-gradient(620px circle at 8% 12%, rgba(255, 93, 143, .48), transparent 60%),
    radial-gradient(560px circle at 92% 18%, rgba(58, 212, 198, .38), transparent 62%),
    radial-gradient(720px circle at 55% 96%, rgba(122, 92, 255, .50), transparent 62%),
    linear-gradient(145deg, #1b1446, #3b1d6e, #0f4c6b) !important;
  background-attachment: fixed !important;
  color: #ffffff;
}
[data-testid="stHeader"], [data-testid="stToolbar"] { background: transparent !important; }
.block-container { max-width: 1080px; padding-top: 2.2rem; padding-bottom: 3rem; }
.stApp h1, .stApp h2, .stApp h3, .stApp h4 { color: #ffffff !important; }
.stApp h1 { font-weight: 800; letter-spacing: -.02em; }
hr { border-color: rgba(255, 255, 255, .15) !important; }

/* ---------- secondary text / captions ---------- */
[data-testid="stCaptionContainer"], .stCaption {
  color: rgba(255, 255, 255, .65) !important;
}
[data-testid="stCaptionContainer"] p { color: rgba(255, 255, 255, .65) !important; }

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] {
  background: rgba(15, 11, 42, .62) !important;
  border-right: 1px solid rgba(255, 255, 255, .15);
  backdrop-filter: blur(20px); -webkit-backdrop-filter: blur(20px);
}
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3, [data-testid="stSidebar"] p,
[data-testid="stSidebar"] li { color: #ffffff !important; }
[data-testid="stSidebar"] hr { border-color: rgba(255, 255, 255, .15) !important; }

/* ---------- inputs / textarea / selectbox ---------- */
[data-testid="stTextInput"] input,
[data-testid="stTextArea"] textarea,
[data-testid="stNumberInput"] input {
  background: rgba(255, 255, 255, .10) !important;
  color: #ffffff !important;
  border: 1px solid rgba(255, 255, 255, .25) !important;
  border-radius: 12px !important;
  backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, .08);
}
[data-testid="stTextInput"] input:focus,
[data-testid="stTextArea"] textarea:focus {
  border-color: rgba(255, 154, 92, .95) !important;
  box-shadow: 0 0 0 3px rgba(255, 93, 143, .22) !important;
  outline: none !important;
}
[data-testid="stTextInput"] input::placeholder,
[data-testid="stTextArea"] textarea::placeholder { color: rgba(255, 255, 255, .45) !important; }
[data-testid="stTextInput"] label, [data-testid="stTextArea"] label,
[data-testid="stSelectbox"] label, [data-testid="stNumberInput"] label {
  color: rgba(255, 255, 255, .85) !important; font-weight: 600 !important;
}
[data-baseweb="input"], [data-baseweb="textarea"], [data-baseweb="base-input"] {
  background: transparent !important; border: none !important;
}
[data-baseweb="textarea"] {
  background: rgba(255, 255, 255, .10) !important;
  border: 1px solid rgba(255, 255, 255, .25) !important;
  border-radius: 12px !important;
}
[data-baseweb="select"] > div {
  background: rgba(255, 255, 255, .10) !important;
  border: 1px solid rgba(255, 255, 255, .25) !important;
  border-radius: 12px !important;
  color: #ffffff !important;
  backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px);
}
[data-baseweb="select"] span { color: #ffffff !important; }
[data-baseweb="select"] svg { fill: rgba(255, 255, 255, .8) !important; }
[data-baseweb="menu"], [data-baseweb="popover"] ul {
  background: #241a52 !important;
  border: 1px solid rgba(255, 255, 255, .20) !important;
  border-radius: 12px !important;
}
[data-baseweb="menu"] li { color: #ffffff !important; }
[data-baseweb="menu"] li:hover { background: rgba(255, 93, 143, .25) !important; }

/* Streamlit 1.67 selectbox uses a React-Aria combobox instead of baseweb. */
[data-testid="stSelectbox"] .react-aria-ComboBox > div[role="group"] {
  background: rgba(255, 255, 255, .10) !important;
  border: 1px solid rgba(255, 255, 255, .25) !important;
  border-radius: 12px !important;
  color: #ffffff !important;
  padding: 0 .55rem !important;
  backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, .08);
}
[data-testid="stSelectbox"] .react-aria-ComboBox > div[role="group"]:focus-within {
  border-color: rgba(255, 154, 92, .95) !important;
  box-shadow: 0 0 0 3px rgba(255, 93, 143, .22) !important;
}
[data-testid="stSelectbox"] input[role="combobox"] {
  background: transparent !important;
  border: none !important;
  color: #ffffff !important;
  -webkit-text-fill-color: #ffffff !important;
  box-shadow: none !important;
  opacity: 1 !important;
}
[data-testid="stSelectbox"] button {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  color: rgba(255, 255, 255, .85) !important;
  min-height: 0 !important;
  padding: 0 .2rem !important;
}
[data-testid="stSelectbox"] button svg,
[data-testid="stSelectbox"] svg { fill: rgba(255, 255, 255, .85) !important; color: rgba(255, 255, 255, .85) !important; }
[role="listbox"] {
  background: #241a52 !important;
  border: 1px solid rgba(255, 255, 255, .20) !important;
  border-radius: 12px !important;
  color: #ffffff !important;
  box-shadow: 0 14px 40px rgba(0, 0, 0, .45) !important;
}
[role="option"] { color: #ffffff !important; }
[role="option"][data-focused="true"], [role="option"]:hover, [role="option"][aria-selected="true"] {
  background: rgba(255, 93, 143, .28) !important;
  color: #ffffff !important;
}
[data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] {
  color: rgba(255, 255, 255, .88) !important;
  font-weight: 600 !important;
}

/* ---------- buttons / download button ---------- */
.stButton > button, .stDownloadButton > button {
  border-radius: 999px !important;
  border: 1px solid rgba(255, 255, 255, .28) !important;
  background: rgba(255, 255, 255, .10) !important;
  color: #ffffff !important;
  backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px);
  font-weight: 600 !important;
  padding: .5rem 1.05rem !important;
  transition: transform .12s ease, box-shadow .2s ease, background .2s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  background: rgba(255, 255, 255, .18) !important;
  border-color: rgba(255, 255, 255, .45) !important;
  color: #ffffff !important;
  transform: translateY(-1px);
}
.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"],
.stButton > button[data-testid="stBaseButton-primaryFormSubmit"],
.stDownloadButton > button {
  background: linear-gradient(135deg, #ff5d8f, #ff9a5c) !important;
  border: none !important;
  color: #ffffff !important;
  box-shadow: 0 8px 26px rgba(255, 93, 143, .45) !important;
}
.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover,
.stDownloadButton > button:hover {
  box-shadow: 0 10px 30px rgba(255, 93, 143, .60) !important;
  filter: brightness(1.05);
}
.stButton > button:disabled, .stDownloadButton > button:disabled {
  opacity: .45 !important;
  box-shadow: none !important;
}
.stButton > button p, .stDownloadButton > button p {
  color: inherit !important; font-weight: 600 !important;
}

/* ---------- pill tabs (Streamlit 1.67 React-Aria tabs + legacy baseweb) ---------- */
.stTabs [role="tablist"] {
  gap: 6px !important;
  width: fit-content;
  max-width: 100%;
  background: rgba(255, 255, 255, .08) !important;
  border: 1px solid rgba(255, 255, 255, .20) !important;
  border-radius: 999px !important;
  padding: 5px !important;
  backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
  flex-wrap: wrap;
  box-shadow: none !important;
  overflow: visible !important;
}
.stTabs [role="tablist"]::before,
.stTabs [role="tablist"]::after,
.stTabs .react-aria-SelectionIndicator {
  display: none !important; content: none !important;
}
.stTabs [data-testid="stTab"],
.stTabs [role="tab"] {
  height: auto !important;
  min-height: 0 !important;
  padding: 8px 18px !important;
  margin: 0 !important;
  border: none !important;
  border-radius: 999px !important;
  background: transparent !important;
  color: rgba(255, 255, 255, .75) !important;
  font-weight: 600 !important;
  box-shadow: none !important;
  transition: background .18s ease, color .18s ease, box-shadow .18s ease;
}
.stTabs [data-testid="stTab"]:hover,
.stTabs [role="tab"]:hover { color: #ffffff !important; background: rgba(255, 255, 255, .08) !important; }
.stTabs [data-testid="stTab"] p,
.stTabs [role="tab"] p { color: inherit !important; font-weight: 600 !important; }
.stTabs [data-testid="stTab"][aria-selected="true"],
.stTabs [role="tab"][aria-selected="true"] {
  background: linear-gradient(135deg, #ff5d8f, #ff9a5c) !important;
  color: #ffffff !important;
  box-shadow: 0 6px 20px rgba(255, 93, 143, .38) !important;
}
.stTabs [data-testid="stTabPanel"],
.stTabs [role="tabpanel"] { padding-top: 1.1rem; background: transparent !important; }

/* ---------- expander ---------- */
[data-testid="stExpander"] {
  background: rgba(255, 255, 255, .12) !important;
  border: 1px solid rgba(255, 255, 255, .25) !important;
  border-radius: 18px !important;
  backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px);
  box-shadow: 0 8px 30px rgba(0, 0, 0, .25);
  overflow: hidden;
}
[data-testid="stExpander"] details { background: transparent !important; }
[data-testid="stExpander"] summary { color: #ffffff !important; font-weight: 600; }
[data-testid="stExpander"] summary p { color: #ffffff !important; }
[data-testid="stExpander"] summary svg { fill: #ffffff !important; }
[data-testid="stExpander"] p, [data-testid="stExpander"] li {
  color: rgba(255, 255, 255, .82) !important;
}

/* ---------- alerts ---------- */
[data-testid="stAlert"] {
  background: rgba(255, 255, 255, .12) !important;
  border: 1px solid rgba(255, 255, 255, .25) !important;
  border-radius: 14px !important;
  backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
  color: #ffffff !important;
}
[data-testid="stAlert"] p, [data-testid="stAlert"] div { color: #ffffff !important; }

/* ---------- bordered containers (admin report cards)
   Streamlit <=1.4x used stVerticalBlockBorderWrapper; 1.67 keeps the border
   on a stVerticalBlock and adds the `st-key-<key>` class for keyed containers. */
[data-testid="stVerticalBlockBorderWrapper"],
[class*="st-key-report_card_"] {
  background: rgba(255, 255, 255, .12) !important;
  border: 1px solid rgba(255, 255, 255, .25) !important;
  border-radius: 18px !important;
  backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px);
  box-shadow: 0 8px 30px rgba(0, 0, 0, .28) !important;
  padding: 1rem 1.1rem !important;
}
[data-testid="stVerticalBlockBorderWrapper"] > div {
  background: transparent !important; border: none !important;
}

/* ---------- shared glass card ---------- */
.fr-glass {
  background: rgba(255, 255, 255, .12);
  border: 1px solid rgba(255, 255, 255, .25);
  border-radius: 18px;
  backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px);
  box-shadow: 0 8px 32px rgba(0, 0, 0, .28);
  padding: 1.05rem 1.15rem;
  color: #ffffff;
  margin-bottom: .85rem;
}
.fr-card-title { font-size: 1rem; font-weight: 700; color: #ffffff; margin: 0 0 .8rem; }
.fr-label {
  font-size: .72rem; font-weight: 700; letter-spacing: .12em;
  color: rgba(255, 255, 255, .65); margin: 0 0 .35rem; text-transform: uppercase;
}
.fr-muted { color: rgba(255, 255, 255, .65); }
.fr-note {
  font-size: .82rem; color: rgba(255, 255, 255, .65);
  margin: .65rem 0 0; line-height: 1.45;
}
.fr-hint {
  font-size: .78rem; color: rgba(255, 255, 255, .65); margin-top: .6rem;
  display: flex; flex-wrap: wrap; gap: .35rem 1rem; align-items: center;
}
.fr-swatch {
  display: inline-block; width: 9px; height: 9px; border-radius: 2px;
  margin-right: 5px; vertical-align: middle;
}
.fr-section-title {
  font-size: 1.15rem; font-weight: 800; margin: 1.15rem 0 .35rem; color: #ffffff;
}
.fr-section-sub {
  font-size: .85rem; color: rgba(255, 255, 255, .65);
  margin: 0 0 .65rem; line-height: 1.45;
}

/* ---------- review highlight panel ---------- */
.fr-review {
  background: rgba(10, 8, 36, .30);
  border: 1px solid rgba(255, 255, 255, .14);
  border-radius: 12px;
  padding: .95rem 1rem;
  font-size: 1rem; line-height: 1.65; color: #ffffff;
  min-height: 180px; word-break: break-word;
}
.fr-review .hl-fake {
  background: rgba(255, 93, 143, .32); color: #ffd6e2;
  border-bottom: 2px solid #ff5d8f; padding: 0 3px; border-radius: 4px;
}
.fr-review .hl-genuine {
  background: rgba(58, 212, 198, .24); color: #cbfff8;
  border-bottom: 2px solid #3ad4c6; padding: 0 3px; border-radius: 4px;
}

/* ---------- verdict card + gauge ---------- */
.fr-verdict-card { position: relative; }
.fr-verdict-card.genuine {
  border-color: rgba(58, 212, 198, .70);
  box-shadow: 0 0 34px rgba(58, 212, 198, .30), 0 8px 32px rgba(0, 0, 0, .28);
}
.fr-verdict-card.unclear {
  border-color: rgba(255, 207, 102, .70);
  box-shadow: 0 0 34px rgba(255, 207, 102, .28), 0 8px 32px rgba(0, 0, 0, .28);
}
.fr-verdict-card.fake {
  border-color: rgba(255, 93, 143, .78);
  box-shadow: 0 0 36px rgba(255, 93, 143, .36), 0 8px 32px rgba(0, 0, 0, .28);
}
.fr-verdict { font-size: 1.95rem; font-weight: 800; margin: 0; line-height: 1.1; }
.fr-verdict.genuine { color: #5ff0e3; }
.fr-verdict.unclear { color: #ffd166; }
.fr-verdict.fake { color: #ff7fa5; }
.fr-verdict-sub { font-size: .95rem; color: rgba(255, 255, 255, .82); margin: .35rem 0 0; }
.fr-verdict-note {
  font-size: .88rem; color: rgba(255, 255, 255, .65);
  margin: .65rem 0 0; line-height: 1.4;
}
.fr-gauge { margin: .95rem 0 .2rem; }
.fr-gauge-track { position: relative; padding: 7px 0; }
.fr-gauge-bar {
  height: 14px; border-radius: 999px;
  background: linear-gradient(90deg, #3ad4c6 0%, #7fe07a 32%, #ffd166 50%,
                              #ffb04a 62%, #ff7a6b 72%, #ff5d8f 100%);
  box-shadow: inset 0 0 0 1px rgba(255, 255, 255, .25);
}
.fr-gauge-marker {
  position: absolute; top: -1px; bottom: -1px; width: 3px;
  background: #ffffff; border-radius: 3px; transform: translateX(-50%);
  box-shadow: 0 0 10px rgba(255, 255, 255, .9); z-index: 2;
}
.fr-gauge-marker::after {
  content: ""; position: absolute; left: 50%; top: -5px;
  width: 12px; height: 12px; border-radius: 50%; background: #ffffff;
  transform: translateX(-50%); box-shadow: 0 0 10px rgba(255, 255, 255, .95);
}
.fr-gauge-labels {
  display: grid; grid-template-columns: 1fr auto 1fr; gap: 4px;
  font-size: .70rem; font-weight: 600; white-space: nowrap;
  color: rgba(255, 255, 255, .70); margin-top: .15rem;
}
.fr-gauge-labels span:nth-child(1) { text-align: left; }
.fr-gauge-labels span:nth-child(2) { text-align: center; }
.fr-gauge-labels span:nth-child(3) { text-align: right; }
.fr-legend {
  display: flex; gap: 14px; flex-wrap: wrap; font-size: .82rem;
  color: rgba(255, 255, 255, .75); margin-top: .75rem;
}
.fr-dot {
  display: inline-block; width: 9px; height: 9px;
  border-radius: 50%; margin-right: 5px;
}

/* ---------- "What stood out" contribution bars ---------- */
.fr-sig-card { padding: .9rem 1.05rem; }
.fr-sig-row {
  display: grid; grid-template-columns: minmax(90px, 150px) 1fr 52px;
  gap: .65rem; align-items: center; padding: .30rem 0;
}
.fr-sig-word {
  font-weight: 600; font-size: .88rem;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.fr-sig-track {
  height: 10px; border-radius: 999px;
  background: rgba(255, 255, 255, .08); overflow: hidden;
}
.fr-sig-bar { height: 100%; border-radius: 999px; }
.fr-sig-bar.fake {
  background: linear-gradient(90deg, #ff9a5c, #ff5d8f);
  box-shadow: 0 0 12px rgba(255, 93, 143, .45);
}
.fr-sig-bar.genuine {
  background: linear-gradient(90deg, #3ad4c6, #7fe07a);
  box-shadow: 0 0 12px rgba(58, 212, 198, .35);
}
.fr-sig-num {
  font-size: .82rem; font-weight: 700; text-align: right;
  font-variant-numeric: tabular-nums;
}
.fr-sig-num.fake { color: #ff9aae; }
.fr-sig-num.genuine { color: #7ff0e5; }

/* ---------- scorecard ---------- */
.fr-scorecard { margin-top: 1rem; }
.fr-sc-head {
  display: flex; justify-content: space-between; gap: .75rem;
  align-items: flex-start; flex-wrap: wrap;
}
.fr-sc-id { font-size: 1.3rem; font-weight: 800; word-break: break-word; }
.fr-band {
  display: inline-block; padding: .3rem .8rem; border-radius: 999px;
  font-size: .78rem; font-weight: 700; border: 1px solid transparent;
  white-space: nowrap;
}
.fr-band.normal {
  background: rgba(58, 212, 198, .20); color: #8ff5ec;
  border-color: rgba(58, 212, 198, .55);
}
.fr-band.watch {
  background: rgba(255, 207, 102, .18); color: #ffd98a;
  border-color: rgba(255, 207, 102, .55);
}
.fr-band.high {
  background: rgba(255, 93, 143, .22); color: #ff9ab5;
  border-color: rgba(255, 93, 143, .65);
}
.fr-band.insufficient {
  background: rgba(255, 255, 255, .12); color: rgba(255, 255, 255, .72);
  border-color: rgba(255, 255, 255, .28);
}
.fr-stats {
  display: grid; grid-template-columns: repeat(6, minmax(0, 1fr));
  gap: .55rem; margin-top: .9rem;
}
.fr-stat {
  background: rgba(255, 255, 255, .08);
  border: 1px solid rgba(255, 255, 255, .16);
  border-radius: 12px; padding: .6rem .65rem;
  display: flex; flex-direction: column; gap: .15rem; min-width: 0;
}
.fr-stat-num { font-size: 1.32rem; font-weight: 800; line-height: 1.1; }
.fr-stat-lbl { font-size: .68rem; color: rgba(255, 255, 255, .65); line-height: 1.25; }
.fr-sc-foot {
  font-size: .78rem; color: rgba(255, 255, 255, .60);
  margin-top: .75rem; line-height: 1.45;
}
.fr-signal-note {
  margin-top: .7rem; padding: .55rem .75rem; border-radius: 10px;
  background: rgba(255, 255, 255, .08);
  border: 1px solid rgba(255, 255, 255, .16);
  font-size: .86rem; font-weight: 700; color: #ffe3ec;
}

/* ---------- review history chart (HTML/CSS, no JS) ---------- */
.fr-hist-card { padding: 1rem 1.05rem .85rem; margin-top: .35rem; }
.fr-hist-head {
  display: flex; justify-content: space-between; align-items: center;
  gap: .5rem; flex-wrap: wrap;
}
.fr-hist-key {
  display: flex; align-items: center; gap: .4rem;
  font-size: .72rem; color: rgba(255, 255, 255, .65);
}
.fr-hist-dash { display: inline-block; width: 22px; border-top: 2px dashed #ffd166; }
.fr-hist-scroll { overflow-x: auto; padding: .15rem 0 .1rem; }
.fr-hist-cols { display: flex; justify-content: center; align-items: flex-end; }
.fr-hist-col { flex: 1 1 0; min-width: 42px; max-width: 72px; }
.fr-hist-track { position: relative; height: 150px; margin-top: 20px; }
.fr-hist-track::after {
  content: ""; position: absolute; left: 0; right: 0; bottom: 70%;
  border-top: 2px dashed rgba(255, 209, 102, .9); z-index: 3; pointer-events: none;
}
.fr-hist-bar {
  position: absolute; left: 17%; right: 17%; bottom: 0;
  border-radius: 6px 6px 2px 2px; min-height: 3px; z-index: 2;
}
.fr-hist-bar.flagged {
  background: linear-gradient(180deg, #ff9a5c, #ff5d8f);
  box-shadow: 0 0 14px rgba(255, 93, 143, .45);
}
.fr-hist-bar.ok {
  background: linear-gradient(180deg, #7fe07a, #3ad4c6);
  box-shadow: 0 0 14px rgba(58, 212, 198, .35);
}
.fr-hist-val {
  position: absolute; bottom: 100%; left: 50%; transform: translateX(-50%);
  margin-bottom: 3px; font-size: .68rem; font-weight: 700;
  color: rgba(255, 255, 255, .85); white-space: nowrap;
}
.fr-hist-lbl { text-align: center; font-size: .68rem; color: rgba(255, 255, 255, .60); margin-top: 5px; }

/* ---------- reviewer's review list ---------- */
.fr-rev-list { margin-top: .15rem; }
.fr-rev-item { padding: .7rem 0; border-top: 1px solid rgba(255, 255, 255, .12); }
.fr-card-title + .fr-rev-item { border-top: none; padding-top: .1rem; }
.fr-rev-top {
  display: flex; align-items: center; gap: .55rem;
  flex-wrap: wrap; margin-bottom: .35rem;
}
.fr-mark {
  font-size: .64rem; font-weight: 800; letter-spacing: .08em;
  padding: .18rem .55rem; border-radius: 999px; border: 1px solid;
}
.fr-mark.flagged {
  background: rgba(255, 93, 143, .22); color: #ff9ab5;
  border-color: rgba(255, 93, 143, .60);
}
.fr-mark.ok {
  background: rgba(58, 212, 198, .18); color: #8ff5ec;
  border-color: rgba(58, 212, 198, .50);
}
.fr-rev-meta { font-size: .74rem; color: rgba(255, 255, 255, .60); }
.fr-rev-text {
  font-size: .86rem; color: rgba(255, 255, 255, .82); line-height: 1.5;
  white-space: pre-wrap; word-break: break-word;
}

/* ---------- admin filter pills (fit "Confirmed" on narrow columns) ---------- */
[class*="st-key-admin_filter"] button {
  padding: .45rem .35rem !important;
}
[class*="st-key-admin_filter"] button p {
  font-size: .84rem !important; white-space: nowrap;
}

/* ---------- admin report cards (inside bordered container) ---------- */
.fr-rep-card { color: #ffffff; }
.fr-rep-head {
  display: flex; justify-content: space-between; align-items: center;
  gap: .6rem; flex-wrap: wrap; margin-bottom: .5rem;
}
.fr-rep-title { font-size: 1.02rem; font-weight: 800; }
.fr-status {
  font-size: .7rem; font-weight: 800; padding: .25rem .7rem;
  border-radius: 999px; border: 1px solid; white-space: nowrap;
  letter-spacing: .03em;
}
.fr-status.pending {
  background: rgba(255, 207, 102, .18); color: #ffd98a;
  border-color: rgba(255, 207, 102, .55);
}
.fr-status.confirmed {
  background: rgba(58, 212, 198, .20); color: #8ff5ec;
  border-color: rgba(58, 212, 198, .55);
}
.fr-status.dismissed {
  background: rgba(255, 255, 255, .12); color: rgba(255, 255, 255, .70);
  border-color: rgba(255, 255, 255, .28);
}
.fr-rep-line { font-size: .88rem; color: rgba(255, 255, 255, .86); line-height: 1.45; margin: .2rem 0; }
.fr-rep-k {
  display: inline-block; min-width: 8.2rem; font-size: .68rem; font-weight: 800;
  letter-spacing: .08em; text-transform: uppercase;
  color: rgba(255, 255, 255, .55); margin-right: .4rem;
}
.fr-rep-ev { color: rgba(255, 255, 255, .75); }
.fr-rep-meta { font-size: .72rem; color: rgba(255, 255, 255, .55); margin-top: .4rem; }

/* ---------- AI-written signal (separate card, gauge, bars, heatmap) ---------- */
.fr-ai-section { margin-top: 1.6rem; }
.fr-ai-badge {
  display: inline-block; font-size: .62rem; font-weight: 800; letter-spacing: .08em;
  padding: .18rem .55rem; border-radius: 999px; vertical-align: middle;
  border: 1px solid rgba(197, 139, 255, .60); color: #e6d2ff;
  background: rgba(180, 139, 255, .18); margin-left: .45rem;
}
.fr-ai-card.human, .fr-ai-card.ai, .fr-ai-card.mixed { position: relative; }
.fr-ai-card.human {
  border-color: rgba(58, 212, 198, .70);
  box-shadow: 0 0 30px rgba(58, 212, 198, .24), 0 8px 32px rgba(0, 0, 0, .28);
}
.fr-ai-card.mixed {
  border-color: rgba(255, 209, 102, .70);
  box-shadow: 0 0 30px rgba(255, 209, 102, .22), 0 8px 32px rgba(0, 0, 0, .28);
}
.fr-ai-card.ai {
  border-color: rgba(255, 93, 143, .75);
  box-shadow: 0 0 32px rgba(255, 93, 143, .30), 0 8px 32px rgba(0, 0, 0, .28);
}
.fr-ai-headline { font-size: 1.6rem; font-weight: 800; margin: 0; line-height: 1.15; }
.fr-ai-headline.human { color: #5ff0e3; }
.fr-ai-headline.mixed { color: #ffd166; }
.fr-ai-headline.ai { color: #ff9ab5; }
.fr-ai-gauge .fr-gauge-bar {
  background: linear-gradient(90deg, #3ad4c6 0%, #7fe07a 26%, #ffd166 50%,
                              #ff9a5c 66%, #ff5d8f 100%);
}
.fr-gauge-tick {
  position: absolute; top: 1px; bottom: 1px; width: 0; z-index: 1;
  border-left: 1px dashed rgba(255, 255, 255, .55);
}
.fr-review .hl-ai {
  background: rgba(180, 139, 255, .30); color: #f0dcff;
  border-bottom: 2px solid #c58bff; padding: 0 3px; border-radius: 4px;
}
.fr-review .hl-human {
  background: rgba(58, 212, 198, .24); color: #cbfff8;
  border-bottom: 2px solid #3ad4c6; padding: 0 3px; border-radius: 4px;
}
.fr-ai-bars .fr-sig-row { grid-template-columns: minmax(110px, 185px) 1fr 52px; }
.fr-sig-bar.ai {
  background: linear-gradient(90deg, #b48bff, #ff5d8f);
  box-shadow: 0 0 12px rgba(255, 93, 143, .42);
}
.fr-sig-bar.human {
  background: linear-gradient(90deg, #3ad4c6, #7fe07a);
  box-shadow: 0 0 12px rgba(58, 212, 198, .35);
}
.fr-sig-num.ai { color: #ff9ab5; }
.fr-sig-num.human { color: #7ff0e5; }
.fr-sent-card { padding: .95rem 1.05rem .85rem; }
.fr-sent-head {
  display: flex; justify-content: space-between; align-items: baseline;
  gap: .5rem; flex-wrap: wrap; margin-bottom: .45rem;
}
.fr-sent-key { font-size: .68rem; color: rgba(255, 255, 255, .60); }
.fr-sent-row {
  display: grid; grid-template-columns: 128px 1fr; gap: .65rem;
  align-items: center; padding: .42rem 0;
  border-top: 1px solid rgba(255, 255, 255, .10);
}
.fr-sent-meter {
  position: relative; height: 12px; border-radius: 999px;
  background: rgba(255, 255, 255, .09); overflow: hidden;
}
.fr-sent-fill { height: 100%; border-radius: 999px; min-width: 2px; }
.fr-sent-row.human .fr-sent-fill { background: linear-gradient(90deg, #3ad4c6, #7fe07a); }
.fr-sent-row.mixed .fr-sent-fill { background: linear-gradient(90deg, #ffd166, #ff9a5c); }
.fr-sent-row.ai .fr-sent-fill { background: linear-gradient(90deg, #b48bff, #ff5d8f); }
.fr-sent-pct {
  position: absolute; inset: 0; display: flex; align-items: center;
  justify-content: center; font-size: .58rem; font-weight: 800;
  color: #ffffff; text-shadow: 0 1px 3px rgba(0, 0, 0, .70);
}
.fr-sent-text { font-size: .84rem; line-height: 1.45; color: rgba(255, 255, 255, .86); }

/* ---------- mobile readability ---------- */
@media (max-width: 720px) {
  .block-container { padding-left: 1rem !important; padding-right: 1rem !important; padding-top: 1.3rem; }
  .fr-stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .fr-verdict { font-size: 1.6rem; }
  .fr-ai-headline { font-size: 1.4rem; }
  .fr-sig-row { grid-template-columns: minmax(70px, 110px) 1fr 46px; gap: .45rem; }
  .fr-ai-bars .fr-sig-row { grid-template-columns: minmax(70px, 120px) 1fr 46px; }
  .fr-sent-row { grid-template-columns: 92px 1fr; gap: .45rem; }
  .fr-hist-track { height: 130px; }
  .fr-rep-k { display: block; min-width: 0; margin-bottom: .05rem; }
  .fr-review { font-size: .95rem; min-height: 120px; }
  .stTabs [data-baseweb="tab"] { padding: 7px 13px !important; }
}
</style>
"""


# ---------------------------------------------------------------------------
# Model loading + session helpers
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_detector(model_path: str) -> FakeReviewDetector:
    return FakeReviewDetector(model_path)


@st.cache_resource(show_spinner=False)
def load_ai_detector(model_path: str) -> AITextDetector:
    return AITextDetector(model_path)


def _reason_key(reviewer_id: str, nonce: int) -> str:
    return f"report_reason::{reviewer_id}::{nonce}"


def _comment_key(reviewer_id: str, nonce: int) -> str:
    return f"report_comment::{reviewer_id}::{nonce}"


def clear_review() -> None:
    st.session_state.review = ""
    st.session_state.pop("analysis", None)


def load_example(kind: str) -> None:
    st.session_state.review = EXAMPLES[kind]
    st.session_state.pop("analysis", None)


def set_reason(key: str, reason: str) -> None:
    st.session_state[key] = reason


def set_admin_filter(name: str) -> None:
    st.session_state["admin_filter"] = name


def update_report_status(report_id: int, status: str) -> None:
    rf.set_report_status(DB_PATH, report_id, status)
    st.session_state["flash"] = (
        "success",
        f"Report #{report_id} marked {status}. This only changes the report status "
        "— no automatic action is taken.",
    )


# ---------------------------------------------------------------------------
# HTML blocks that depend on the verdict/threshold logic
# ---------------------------------------------------------------------------
def verdict_markup(kind: str, headline: str, detail: str, note: str,
                   probability: float, threshold: float) -> str:
    """Glass verdict card with a gradient gauge and P(fake) marker."""
    label_colour = BAND_COLOURS.get(kind, "#ffffff")
    return (
        f'<div class="fr-glass fr-verdict-card {kind}">'
        '<div class="fr-label">VERDICT</div>'
        f'<div class="fr-verdict {kind}">{html.escape(headline)}</div>'
        f'<div class="fr-verdict-sub">{html.escape(detail)}</div>'
        f'{rf.gauge_html(probability)}'
        '<div class="fr-legend">'
        '<span><i class="fr-dot" style="background:#3ad4c6"></i>genuine · below 0.50</span>'
        '<span><i class="fr-dot" style="background:#ffd166"></i>not sure · 0.50–0.70</span>'
        '<span><i class="fr-dot" style="background:#ff5d8f"></i>likely fake · ≥ 0.70</span>'
        '</div>'
        f'<div class="fr-verdict-note">{html.escape(note)}</div>'
        '</div>'
    )


def _ai_reliability_caption() -> str:
    """Short, honest caption built from reports/ai_metrics.json if present."""
    m = AI_METRICS or {}
    held = m.get("heldout") or {}
    overall = held.get("overall_at_0.50") or {}
    t65 = next(
        (r for r in held.get("thresholds", []) if abs(float(r.get("threshold", 0)) - 0.65) < 1e-6),
        {},
    )
    ext = (m.get("robustness") or {}).get("maide_up_english") or {}
    parts = []
    if overall:
        parts.append(
            f"Unseen-hotel test: accuracy {overall['accuracy'] * 100:.0f}%, "
            f"F1 {overall['f1_ai'] * 100:.0f}%, AUC {overall.get('roc_auc', 0):.2f}."
        )
    if t65:
        parts.append(
            f"At the 0.65 band, {t65['precision_ai'] * 100:.0f}% of flagged reviews "
            f"were AI and {t65['human_fpr'] * 100:.0f}% of human reviews crossed it."
        )
    if ext:
        parts.append(
            f"On a different external corpus (Booking.com real vs GPT-4) F1 drops to "
            f"{ext.get('f1_ai_at_0.50', 0) * 100:.0f}% — it is tuned to this domain, "
            "not a universal AI detector."
        )
    return " ".join(parts)


def _ai_card_markup(band: str, label: str, probability_ai: float) -> str:
    pct = round(float(probability_ai) * 100)
    if band == "human":
        detail = f"{100 - pct}% likely human-written · P(AI) {probability_ai:.2f}"
    elif band == "ai":
        detail = f"{pct}% likely AI-generated · P(AI) {probability_ai:.2f}"
    else:
        detail = f"Mixed signals · P(AI) {probability_ai:.2f} (uncertain zone 0.35–0.65)"
    note = AI_BAND_NOTES.get(band, "")
    return (
        f'<div class="fr-glass fr-ai-card {band}">'
        '<div class="fr-label">AI-WRITTEN SIGNAL · P(AI-GENERATED)</div>'
        f'<div class="fr-ai-headline {band}">{html.escape(label)}</div>'
        f'<div class="fr-verdict-sub">{html.escape(detail)}</div>'
        f'{ai_gauge_html(probability_ai)}'
        '<div class="fr-legend">'
        '<span><i class="fr-dot" style="background:#3ad4c6"></i>human-written · below 0.35</span>'
        '<span><i class="fr-dot" style="background:#ffd166"></i>mixed · 0.35–0.65</span>'
        '<span><i class="fr-dot" style="background:#ff5d8f"></i>likely AI · ≥ 0.65</span>'
        '</div>'
        f'<div class="fr-verdict-note">{html.escape(note)}</div>'
        '</div>'
    )


def render_ai_section(entry: dict) -> None:
    """Render the separate AI-written signal (never mixed with paid/fake)."""
    ai = entry.get("ai")
    if not ai:
        return
    text = entry["text"]
    band = str(ai["band"])
    label = str(ai["band_label"])
    prob = float(ai["probability_ai"])
    features = ai.get("features", [])

    st.markdown('<div class="fr-ai-section"></div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="fr-section-title">AI-written review signal'
        '<span class="fr-ai-badge">SEPARATE SIGNAL</span></div>'
        '<div class="fr-section-sub">This detector asks a different question: does the '
        'wording look like it was written by an AI? It uses its own model and is '
        '<b>never mixed</b> into the fake/genuine verdict above.</div>',
        unsafe_allow_html=True,
    )

    ai_col, card_col = st.columns([1.05, 1])
    with ai_col:
        highlighted, n_hl = highlight_ai_review(text, features)
        hint = (
            '<div class="fr-hint">'
            '<span><span class="fr-swatch" style="background:#c58bff"></span>'
            'violet = AI-leaning cue</span>'
            '<span><span class="fr-swatch" style="background:#3ad4c6"></span>'
            'teal = human-leaning cue</span>'
            '</div>'
        )
        if not n_hl:
            hint = (
                '<div class="fr-note">No single AI-cliche phrase stood out — the AI '
                'signal comes from the overall wording.</div>'
            )
        st.markdown(
            '<div class="fr-glass">'
            '<div class="fr-label">REVIEW — AI CUES HIGHLIGHTED</div>'
            f'<div class="fr-review">{highlighted}</div>'
            f'{hint}</div>',
            unsafe_allow_html=True,
        )
    with card_col:
        st.markdown(_ai_card_markup(band, label, prob), unsafe_allow_html=True)

    signals = pick_ai_signals(features, band)
    if signals:
        st.markdown(
            '<div class="fr-section-title" style="font-size:1.05rem">'
            'What drove the AI signal</div>',
            unsafe_allow_html=True,
        )
        st.markdown(ai_signal_bars_html(signals), unsafe_allow_html=True)
        st.caption(
            "Each bar is one cue's exact contribution to the AI signal "
            "(transformed value × coefficient). These cues belong to the AI model "
            "only — they do not change the fake/genuine verdict."
        )

    sentences = ai.get("sentences") or []
    if sentences:
        st.markdown(sentence_heatmap_html(sentences), unsafe_allow_html=True)

    caption = _ai_reliability_caption()
    if caption:
        st.caption(caption)


def render_analysis(entry: dict) -> None:
    """Render the saved analysis (persists across reruns, e.g. report submit)."""
    result = entry["result"]
    text = entry["text"]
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
        highlighted, _n_hl = highlight_review(text, result.top_features)
        st.markdown(
            '<div class="fr-glass">'
            '<div class="fr-label">REVIEW — HIGHLIGHTED</div>'
            f'<div class="fr-review">{highlighted}</div>'
            '<div class="fr-hint">'
            '<span><span class="fr-swatch" style="background:#ff5d8f"></span>'
            'red = pushes towards fake</span>'
            '<span><span class="fr-swatch" style="background:#3ad4c6"></span>'
            'green = pushes towards genuine</span>'
            '</div></div>',
            unsafe_allow_html=True,
        )
    with panel_col:
        st.markdown(
            verdict_markup(kind, headline, detail, note, result.probability_fake, cutoff),
            unsafe_allow_html=True,
        )

    # ---- What stood out: word contribution bars (both directions if present) ----
    signals = rf.pick_signals(result.top_features, kind)
    st.markdown('<div class="fr-section-title">What stood out</div>', unsafe_allow_html=True)
    if signals:
        st.markdown(rf.signal_bars_html(signals), unsafe_allow_html=True)
    if kind in {"fake", "genuine"}:
        if signals:
            st.caption(
                "A longer bar means a stronger signal. Numeric values are exact model "
                "contributions (TF-IDF × coefficient); at least one word from the "
                "opposite direction is shown when present. The model also weighs "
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
            "review out of this middle band. Mixed signals are shown in both colours."
        )

    render_ai_section(entry)

    reviewer_id = entry.get("reviewer_id")
    if reviewer_id:
        render_reviewer_section(reviewer_id, scope="analyse")


def render_report_section(reviewer_id: str, stats: dict, scope: str = "analyse") -> None:
    """Report form under the scorecard. Never blocks or bans automatically."""
    st.markdown('<div class="fr-section-title">Report this reviewer</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<div class="fr-section-sub">Reports go to a human admin. Submitting a report '
        'never blocks or bans anyone automatically.</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        f"Auto-attached evidence: {stats['flagged']} flagged / {stats['total']} reviews "
        f"· average fake score {stats['avg_fake']:.2f} · suspicion "
        f"{stats['suspicion']:.2f} ({stats['band']})."
    )

    form = f"{scope}::{reviewer_id}"
    nonce = int(st.session_state.get(f"report_nonce::{form}", 0))
    rkey = _reason_key(form, nonce)
    ckey = _comment_key(form, nonce)
    selected = st.session_state.get(rkey)

    for pair in (rf.REPORT_REASONS[:2], rf.REPORT_REASONS[2:]):
        cols = st.columns(2)
        for col, reason in zip(cols, pair):
            with col:
                st.button(
                    reason,
                    key=f"reason::{scope}::{reviewer_id}::{nonce}::{reason}",
                    type="primary" if selected == reason else "secondary",
                    width="stretch",
                    on_click=set_reason,
                    args=(rkey, reason),
                )

    comment = st.text_area(
        "Optional comment",
        key=f"comment::{ckey}",
        height=80,
        max_chars=500,
        placeholder="What should the admin know? (optional)",
    )
    if st.button("Submit report", key=f"submit_report::{form}::{nonce}",
                 type="primary"):
        chosen = st.session_state.get(rkey)
        if not chosen:
            st.warning("Choose a reason above before submitting the report.")
        else:
            outcome = rf.create_report(DB_PATH, reviewer_id, None, chosen, comment)
            if outcome["ok"]:
                st.session_state[f"report_nonce::{form}"] = nonce + 1
                st.session_state["flash"] = ("success", outcome["message"])
                st.rerun()
            elif outcome["duplicate"]:
                st.info(outcome["message"])
            else:
                st.warning(outcome["message"])


def render_reviewer_section(reviewer_id: str, scope: str = "analyse") -> None:
    """Live scorecard + history chart + review list + report form."""
    stats = rf.get_reviewer_stats(DB_PATH, reviewer_id)
    if stats["total"] == 0:
        st.info(
            f"No reviews saved yet for '{html.escape(reviewer_id)}'. Analyse a review "
            "with this Reviewer ID first."
        )
        return
    st.markdown(rf.scorecard_html(stats), unsafe_allow_html=True)
    reviews = rf.get_reviewer_reviews(DB_PATH, reviewer_id)
    st.markdown(rf.history_chart_html(reviews), unsafe_allow_html=True)
    st.markdown(rf.review_list_html(reviews), unsafe_allow_html=True)
    render_report_section(reviewer_id, stats, scope=scope)


# ---------------------------------------------------------------------------
# App shell
# ---------------------------------------------------------------------------
st.markdown(GLASS_CSS, unsafe_allow_html=True)
rf.init_db(DB_PATH)

try:
    detector = load_detector(MODEL_PATH)
except FileNotFoundError as exc:
    st.error(str(exc))
    st.code("streamlit run app/streamlit_app.py", language="powershell")
    st.stop()

try:
    ai_detector = load_ai_detector(AI_MODEL_PATH)
    ai_load_error = None
except Exception as exc:  # app still works without the optional AI signal
    ai_detector = None
    ai_load_error = str(exc)

# ---- sidebar: demo data + storage note ----
with st.sidebar:
    st.markdown("### Demo data")
    st.caption(
        "Seeds 2 **simulated** reviewers with 5 + 4 reviews (anonymous IDs "
        "SIM-REVIEWER-01 and SIM-REVIEWER-02). Clearly simulated — not real people."
    )
    if st.button("Load demo data", key="load_demo_data_btn", width="stretch"):
        summary = rf.seed_demo_data(DB_PATH, detector, ai_detector=ai_detector)
        if summary["total_added"]:
            parts = ", ".join(f"{rid} ({n})" for rid, n in summary["added"].items())
            st.success(f"Loaded {summary['total_added']} simulated reviews: {parts}.")
        else:
            st.info("Simulated demo data is already loaded.")
    st.caption(
        "Core check: paid/fake wording. Separate AI-written check: "
        + ("ready." if ai_detector is not None else "model not loaded — see Analyse tab.")
    )
    st.divider()
    st.markdown("### Storage note")
    st.caption(
        "SQLite (`reviewer.db`) on Streamlit Community Cloud is temporary storage "
        "— it resets whenever the app restarts or redeploys."
    )
    st.caption("Use anonymous reviewer IDs only. Do not enter real names or personal data.")

# ---- title + flash message ----
st.title("🔍 Fake Review Detection")
st.markdown(
    "Paste a hotel review — the words that decided the verdict are highlighted. "
    "A second, separate check estimates whether the text reads as AI-written, "
    "without changing the fake/genuine verdict. Add an optional reviewer ID to "
    "save it, see a live scorecard and report concerns."
)

if ai_detector is None:
    st.warning(
        "The separate AI-written model is not loaded, so the rest of the app is "
        "running without it. Run `.venv\\Scripts\\python.exe -X utf8 -m "
        "src.train_ai_detector` to rebuild `models/ai_text.joblib`."
        + (f" Details: {ai_load_error}" if ai_load_error else "")
    )

flash = st.session_state.pop("flash", None)
if flash:
    level, message = flash
    (st.success if level == "success" else st.info)(message)

pending_count = rf.count_pending_reports(DB_PATH)
tab_analyse, tab_reviewer, tab_admin = st.tabs(
    ["Analyse", "Reviewer", f"Admin ({pending_count})"]
)

# ============================== TAB 1: ANALYSE ==============================
with tab_analyse:
    st.text_input(
        "Reviewer ID (optional)",
        key="reviewer_id",
        max_chars=40,
        placeholder="e.g. SIM-REVIEWER-01 or any anonymous ID",
        help="Leave empty to analyse without saving. A scorecard is saved only when "
             "an ID is entered. Use an anonymous label, never a real name.",
    )

    if "review" not in st.session_state:
        st.session_state.review = EXAMPLES["genuine"]

    ex_genuine, ex_fake, ex_ai = st.columns(3)
    with ex_genuine:
        st.button(
            "Try a real customer review",
            key="example_genuine",
            width="stretch",
            on_click=load_example,
            args=("genuine",),
        )
    with ex_fake:
        st.button(
            "Try a real paid review",
            key="example_fake",
            width="stretch",
            on_click=load_example,
            args=("fake",),
        )
    with ex_ai:
        st.button(
            "Try an AI-style review",
            key="example_ai",
            width="stretch",
            on_click=load_example,
            args=("ai_written",),
        )

    text = st.text_area(
        "Review",
        key="review",
        height=170,
        placeholder="Paste the review you want to check…",
    )
    word_count = len(text.split())
    if word_count < MIN_WORDS:
        st.caption(f"At least {MIN_WORDS} words are needed for a verdict.")

    analyse_col, clear_col = st.columns([3, 1])
    with analyse_col:
        analyse_clicked = st.button(
            "Analyse review",
            type="primary",
            width="stretch",
            disabled=(word_count == 0),
        )
    with clear_col:
        st.button("Clear", width="stretch", on_click=clear_review)

    if analyse_clicked:
        code, message = rf.validate_review_text(text, MIN_WORDS)
        if code != "ok":
            st.session_state.pop("analysis", None)
            st.warning(message)
        else:
            result = detector.predict(text, top_k=25)
            ai_info = None
            if ai_detector is not None:
                try:
                    ai_info = ai_detector.predict(text).to_dict()
                except Exception:
                    ai_info = None
            rid = (st.session_state.get("reviewer_id") or "").strip()
            saved_id = None
            if rid:
                saved_id = rf.add_review(
                    DB_PATH, rid, text, result.probability_fake,
                    threshold=result.threshold,
                    ai_prob=(ai_info["probability_ai"] if ai_info else None),
                )
            st.session_state["analysis"] = {
                "result": result,
                "ai": ai_info,
                "text": text,
                "reviewer_id": rid,
                "review_id": saved_id,
            }

    if st.session_state.get("analysis"):
        render_analysis(st.session_state["analysis"])

    with st.expander("How reliable is this?"):
        st.markdown(
            """
**Paid/fake verdict**
- Trained on 1,600 real hotel reviews (800 genuine, 800 which people were paid to write).
- Correct on about **87%** of reviews it has never seen.
- It judges **writing style only**, not facts. A well-written fake can pass, and an
  unusual genuine review can be flagged.

**AI-written signal — separate model, never mixed into the verdict above**
- Linear model on word + character TF-IDF and 20 writing-style cues; no deep-learning
  runtime is needed by the app.
- Trained on 1,596 human hotel reviews vs 1,588 GPT-3/Llama hotel reviews, split by
  hotel so the test used 4 hotels the model never saw (636 reviews).
- On that unseen-hotel test it reaches **92% accuracy / F1 0.92 / AUC 0.98**. At the
  0.65 "likely AI-generated" band, 95% of flagged reviews were AI, it caught 87% of
  AI reviews, and 4% of human reviews crossed the line.
- Robustness: it caught 96% of paraphrased GPT-3 reviews at the 0.65 band, but on a
  different external corpus (Booking.com real reviews vs GPT-4) F1 drops to 0.74
  (AUC 0.64). It is tuned to this hotel-review domain, not a universal AI detector.
- Not proof of authorship: human-edited AI text can pass, and polished human writing
  can look AI. It was trained only on GPT-3 and Llama, so newer LLMs may differ.
- A tiny trigram language-model cue was also tested and dropped because it did not
  generalise to unseen hotels (see `reports/ai_metrics.json` → `ablation`).

**Both**
- Reviews shorter than 10 words are not judged at all — there is too little to go on.
- Treat both results as hints, not proof. Never act on them alone.
"""
        )

# ============================== TAB 2: REVIEWER =============================
with tab_reviewer:
    st.markdown(
        '<div class="fr-section-title" style="margin-top:0">Reviewer lookup</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Enter an anonymous reviewer ID to view their live scorecard, review history, "
        "stored reviews and report box. Tip: load demo data from the sidebar to try "
        "SIM-REVIEWER-01 and SIM-REVIEWER-02."
    )
    lookup = st.text_input(
        "Reviewer ID to look up",
        key="lookup_id",
        max_chars=40,
        placeholder="e.g. SIM-REVIEWER-01",
    )
    if st.button("Show scorecard", key="show_scorecard_btn", type="primary"):
        if lookup.strip():
            st.session_state["view_reviewer_id"] = lookup.strip()
        else:
            st.warning("Enter a reviewer ID first.")

    stored_ids = rf.list_reviewer_ids(DB_PATH)
    if stored_ids:

        def _pick_stored_reviewer() -> None:
            picked = st.session_state.get("reviewer_pick")
            if picked and picked in stored_ids:
                st.session_state["view_reviewer_id"] = picked

        st.selectbox(
            "Or pick a stored reviewer ID",
            ["— select a reviewer —"] + stored_ids,
            key="reviewer_pick",
            on_change=_pick_stored_reviewer,
        )

    view_id = st.session_state.get("view_reviewer_id")
    if view_id:
        render_reviewer_section(view_id, scope="lookup")
    else:
        st.caption("No reviewer selected yet.")

# =============================== TAB 3: ADMIN ===============================
with tab_admin:
    try:
        secret_pin = st.secrets["ADMIN_PIN"]
    except Exception:
        secret_pin = None
    admin_pin, pin_source = rf.resolve_admin_pin(secret_pin, os.getenv("ADMIN_PIN"))

    if not st.session_state.get("admin_unlocked"):
        st.markdown(
            '<div class="fr-section-title" style="margin-top:0">Admin access</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            "Reports are reviewed here by a human admin. This area is protected by a PIN."
        )
        pin_input = st.text_input(
            "Admin PIN",
            type="password",
            key="admin_pin_input",
            placeholder="Enter admin PIN",
        )
        if st.button("Unlock admin", key="unlock_admin_btn", type="primary"):
            if pin_input == admin_pin:
                st.session_state["admin_unlocked"] = True
                st.rerun()
            else:
                st.error("Incorrect PIN. Try again.")
        if pin_source == "fallback":
            st.caption(
                "Local demo mode: the default PIN is 1234. Set ADMIN_PIN in "
                ".streamlit/secrets.toml or the environment to change it."
            )
    else:
        if st.button("Lock admin", key="lock_admin_btn"):
            st.session_state["admin_unlocked"] = False
            st.rerun()

        st.markdown(
            '<div class="fr-section-title" style="margin-top:.6rem">Reports</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            "Confirm / Dismiss only changes the report status. Nobody is blocked or "
            "banned automatically."
        )

        current_filter = st.session_state.get("admin_filter", "All")
        if current_filter not in ("All",) + rf.REPORT_STATUSES:
            current_filter = "All"
        filter_cols = st.columns(4)
        for col, name in zip(filter_cols, ("All",) + rf.REPORT_STATUSES):
            with col:
                st.button(
                    name,
                    key=f"admin_filter::{name}",
                    type="primary" if current_filter == name else "secondary",
                    width="stretch",
                    on_click=set_admin_filter,
                    args=(name,),
                )

        reports = rf.list_reports(DB_PATH, current_filter)
        if not reports:
            st.info("No reports in this filter yet.")
        for report in reports:
            with st.container(border=True, key=f"report_card_{report['id']}"):
                st.markdown(rf.report_card_html(report), unsafe_allow_html=True)
                confirm_col, dismiss_col = st.columns(2)
                with confirm_col:
                    st.button(
                        "Confirm",
                        key=f"confirm_report_{report['id']}",
                        type="primary",
                        width="stretch",
                        disabled=(report["status"] == "Confirmed"),
                        on_click=update_report_status,
                        args=(report["id"], "Confirmed"),
                    )
                with dismiss_col:
                    st.button(
                        "Dismiss",
                        key=f"dismiss_report_{report['id']}",
                        width="stretch",
                        disabled=(report["status"] == "Dismissed"),
                        on_click=update_report_status,
                        args=(report["id"], "Dismissed"),
                    )

        st.divider()
        confirmed_ids = rf.confirmed_reviewer_ids(DB_PATH)
        csv_text = rf.confirmed_ids_to_csv(confirmed_ids)
        st.download_button(
            "Export confirmed IDs as CSV",
            data=csv_text,
            file_name="confirmed_reviewer_ids.csv",
            mime="text/csv",
            key="download_confirmed_ids",
            disabled=len(confirmed_ids) == 0,
            width="stretch",
        )
        st.caption(
            f"{len(confirmed_ids)} confirmed reviewer ID(s). The CSV has one anonymous "
            "reviewer_id per row. No automatic blocking or banning happens."
        )
