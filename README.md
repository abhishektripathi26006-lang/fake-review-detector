# Fake Review Detector — 2.0

A minor project that classifies a review as **likely genuine**, **not sure** or
**likely fake**, and shows *which words/phrases* drove that decision. Version
2.0 keeps that paid/fake model untouched and adds a reviewer-level workflow
around it — plus a **separate** AI-written review signal that is never mixed
into the paid/fake verdict.

Built with scikit-learn (TF-IDF + logistic regression), a Streamlit UI and a
local SQLite database. No GPU, no API keys, no paid services — runs offline on
a laptop.

> **New in 2.0**
> - **Reviewer workflow** — optional anonymous Reviewer ID, live scorecard
>   (total, flagged, average fake, average AI score, suspicion score, band),
>   history chart and review list, reports with auto-attached evidence, a
>   PIN-protected Admin queue with Confirm/Dismiss, and CSV export of confirmed
>   anonymous reviewer IDs. See `START_HERE.md` for the double-click guide.
> - **Separate AI-written signal** — a second, independent model
>   (`models/ai_text.joblib`) estimates `P(AI-written)` from the review text.
>   It has its own section in the UI, its own bands
>   (human-written / mixed / likely AI) and its own exact cue explanations.
>   Its score is stored separately as nullable `ai_prob` and **never** changes
>   `P(fake)`, `flagged`, the suspicion score or the paid/fake verdict.
> - **Paid/fake model unchanged** — same data, same TF-IDF + logistic
>   regression pipeline, same 0.70 flag threshold, bands and word-level
>   evidence. The original 18 tests still pass.
> - **Deployed on Streamlit Community Cloud** — live at
>   **https://fake-review-detector-2-0.streamlit.app/** (repo `fake-review-detector`,
>   branch `v2`). Version 1.0 stays live at its old link. For a local run use
>   `run_ui.bat`; note that Cloud SQLite resets on restart, so click **Load demo data**
>   there after a redeploy.

```
 review text ──► paid/fake model (unchanged 1.0 pipeline)
                 clean → TF-IDF word 1-2 + char 3-5 → Logistic Regression
                 ──► P(fake), verdict band, exact word contributions

       │
       └────────► separate AI-written detector (never mixed with P(fake))
                 word + char TF-IDF + 20 style cues → Logistic Regression
                 ──► P(AI), AI band, exact cue contributions
```

---

## 1. What it does

| Input | Output |
|---|---|
| A review (hotel, product, restaurant) | `Looks genuine` / `Not sure` / `Likely fake` / `Too short to judge`, `P(fake)`, top-N features with signed contributions, writing-style stats |
| Same review (2.0, optional) | A separate **AI-written signal**: `Human-written` / `Mixed signals` / `Likely AI-generated`, `P(AI)` on its own gauge, highlighted AI-leaning cues, exact cue contributions and sentence-level scores — **never mixed** into the paid/fake result |

Why this project is defensible in a viva: it is not "call an API and print the
answer". You own the features, the model choice, the evaluation (cross-validation
+ held-out test + confusion matrix) and the explanation layer. Every number in
your report comes from a script you can re-run.

**Honest scope.** Text alone cannot prove a review is fake. This is a
*classifier over writing style + content*, useful as a **signal** in a ranking
pipeline (combined with reviewer history, review bursts, IP/device data). Say
this out loud in your presentation — examiners respect it far more than an
overclaim, and it is the correct framing.

---

## 2. Quickstart (Windows PowerShell)

Python 3.10+ required. On this machine use `py` instead of `python`.

```powershell
cd "Fake Review Detection 2.0"

# 1. environment
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. demo data + train (30 seconds)
py -m src.sample_data
py -m src.train --data data/sample_reviews.csv --model models/demo.joblib

# 3. try it
py -m pytest -q                       # 77 tests: 18 original + 37 for 2.0 + 22 for the AI signal
streamlit run app/streamlit_app.py    # UI at http://localhost:8501
uvicorn api.main:app --reload         # API at http://127.0.0.1:8000/docs
```

On Windows the simplest route is to double-click **`run_ui.bat`** (sets up
`.venv` on first run and opens the 2.0 Streamlit UI). The UI loads
`models/baseline.joblib` and `models/ai_text.joblib`; simply running the
Streamlit app or `pytest` does not need any extra packages beyond
`requirements.txt` (no torch/transformers). A run creates/migrates the local
SQLite file `reviewer.db` in the project folder (`REVIEWER_DB` overrides the
path).

Single prediction from Python:

```python
from src.predict import FakeReviewDetector

detector = FakeReviewDetector()
result = detector.predict(
    "Triple A rate with upgrade to view room was less than $200 which also included "
    "breakfast vouchers. Had a great view of river, lake, Wrigley Bldg. & Tribune "
    "Bldg. Most major restaurants, Shopping, Sightseeing attractions within walking "
    "distance. Large room with a very comfortable bed."
)
print(result.label, result.probability_fake)   # genuine 0.0275
print(result.top_features[:3])
# [{'feature': 'rate', 'contribution': -0.183, 'direction': 'genuine'}, ...]
```

> **Important:** `data/sample_reviews.csv` is template-generated by
> `src/sample_data.py`. It exists so the pipeline runs immediately. A model
> trained on it only proves the code works — it is **not** a result. Download a
> real dataset (section 3) before writing any report.

---

## 3. Real dataset

The loader accepts any CSV with `text` and `label` (case-insensitive), plus an
optional `category`. Labels are normalised automatically:

| labelled as | becomes |
|---|---|
| `deceptive`, `fake`, `CG`, `1` | 1 (fake) |
| `truthful`, `genuine`, `OR`, `0` | 0 (genuine) |

See `data/README.md` for sources. Recommended:

**Ott et al., Deceptive Opinion Spam Corpus** — 1600 hotel reviews, 800 deceptive
(humans paid to write fake positives) + 800 truthful. The standard benchmark for
this task, so you can compare your numbers with published work.

A copy is already downloaded and converted here:

```
data/raw/chotipy.csv     # raw 1600 rows (columns: deceptive, hotel, polarity, source, text)
data/raw/reviews.csv     # converted to text / label / hotel / category
```

Retrain with either of these:

```powershell
# standard stratified split
py -m src.train --data data/raw/reviews.csv --model models/real.joblib

# rigorous split: all reviews of a hotel are in train OR test, never both
py -m src.train --data data/raw/reviews.csv --model models/real_grouped.joblib --group-by hotel
```

Always report the group split when you use this corpus: the deceptive reviews were
written after reading that hotel's truthful ones, so splitting by hotel is the
honest protocol. Expected: **~90% accuracy** (stratified) and **~87%** (grouped),
which matches the ~90% reported in Ott et al. (2011).

---

## 4. Results you should report

`py -m src.train` writes:

- `reports/metrics.json` — dataset stats, 5-fold CV F1, test accuracy/precision/recall/F1/ROC-AUC, confusion matrix
- `reports/confusion_matrix.png`
- `models/*.joblib` — model + training metadata

Measured on the Ott corpus (1,280 train / 320 test reviews):

| Model | Split | Accuracy | F1 (fake) | ROC-AUC |
|---|---|---|---|---|
| Logistic regression, TF-IDF word 1-2 + char 3-5 | stratified random | **0.903** | 0.905 | 0.959 |
| Same model | **grouped by hotel** (honest) | **0.868** | 0.866 | 0.954 |
| Naive Bayes, word TF-IDF | _todo_ | _todo_ | _todo_ | _todo_ |
| Add stylometric features (`src/features.py`) | _todo_ | _todo_ | _todo_ | _todo_ |
| DistilBERT fine-tune (stretch) | _todo_ | _todo_ | _todo_ | _todo_ |

Threshold sweep (5-fold out-of-fold probabilities on all 1,596 reviews). The
default is **0.70**, not 0.50:

| Threshold | Precision (fake) | Recall (fake) | Genuine wrongly flagged |
|---|---|---|---|
| 0.50 | 0.905 | 0.906 | 9.5% |
| 0.60 | 0.948 | 0.821 | 4.5% |
| 0.65 | 0.963 | 0.770 | 3.0% |
| **0.70** | **0.973** | **0.682** | **1.9%** |

Why so strict? A false accusation is much worse than a miss. If the detector
tells a real customer that their honest review is fake, that is a visible,
harmful error; quietly missing one paid review is not. At 0.70 the model is
~97% precise when it says "fake", so it wrongly accuses an honest reviewer
roughly 1 time in 50.

The UI (and `src/predict.py` by default) therefore uses three bands:

| P(fake) | Shown as |
|---|---|
| < 0.50 | **Looks genuine** |
| 0.50 – 0.70 | **Not sure** (signals are mixed) |
| ≥ 0.70 | **Likely fake** |

Reviews under 10 words are not scored at all — a 7-word review carries too
little signal and the model's guess would be dominated by dataset artifacts.

Reporting this table is worth real marks: it shows you chose an operating point
based on the cost of falsely accusing a genuine reviewer, not just "accuracy".

**Synthetic-vs-real ablation (also worth a section).** The same pipeline trained
on `data/sample_reviews.csv` gets 0.96 F1, but only catches 1 of 9 original
human-written fake reviews — it learned template artifacts (`omg`, `!!!`,
`trust me`), not deception. On the Ott corpus it catches 3 of 9. That is a clean
demonstration of why benchmark data matters; put both numbers in your report.

---

## 5. Version 2.0: reviewer workflow + separate AI-written signal

Sections 2–4 still hold: the paid/fake model is the same
`models/baseline.joblib` pipeline and is **not** retrained or re-tuned for 2.0.

### 5.1 Reviewer workflow (Reviewer + Admin tabs)

| Piece | What it does |
|---|---|
| Optional Reviewer ID | On the Analyse tab. Nothing is saved when it is empty; with an ID, one row is added to `reviews` in `reviewer.db`: `reviewer_id`, `text`, `p_fake`, `flagged` (`p_fake >= 0.70`), `ai_prob` (nullable), `created_at`. Use anonymous IDs only. |
| Reviewer scorecard | The Reviewer tab recalculates six live numbers from stored rows: total reviews, flagged reviews, average fake score, average AI score (scored rows only, shows "—" if none), suspicion score and number of reports. |
| Suspicion score | `(flagged + 1) / (total + 2)` — add-one smoothing; band withheld until 3 reviews: `< 0.35` Normal, `0.35–0.60` Watch, `>= 0.60` High-risk. The AI score is never part of this formula. |
| Report this reviewer | Reason chip + optional comment (≤ 500 chars). Evidence is attached automatically: flagged count, total, average fake, suspicion, band, reported review ID, average AI score and scored-review count. Only one Pending report is allowed per review. |
| Admin tab (PIN) | PIN is read from `st.secrets["ADMIN_PIN"]` → `ADMIN_PIN` environment variable → local fallback `1234` (demo only). Filter All / Pending / Confirmed / Dismissed; **Confirm** or **Dismiss** only changes report status — nothing is blocked, banned or deleted; export confirmed anonymous reviewer IDs as a CSV. |

Schema migration: old `reviewer.db` files are upgraded in place on first
connect (`ALTER TABLE reviews ADD COLUMN ai_prob REAL`); old rows keep
`ai_prob = NULL` and are excluded from the average AI score. The separate AI
signal therefore does not change the suspicion formula or the `flagged` logic.

### 5.2 AI-written review signal

This is a **second, independent model** that answers a different question:
"does this text read like it was generated by an LLM?" Its probability is
shown in its own card and stored in its own column. It is **never** combined
with `P(fake)`, `flagged` or the suspicion score.

**Data** (exact counts in `reports/ai_metrics.json`)

| Role | Rows | Source |
|---|---|---|
| Human (label 0) | 1,596 — 800 deceptive + 796 truthful | Ott et al. hotel reviews (`data/raw/chotipy.csv`), after de-duplication |
| AI (label 1) | 1,588 — GPT-3 800 + Llama 788 | `dbuscaldi/op_spam_AI` hotel reviews (`data/raw/op_spam_ai_reviews.csv`), after de-duplication and `words >= 10` |
| Robustness only | 799 paraphrased GPT-3 | same source (`paraphrased_gpt3`); never used for training or the split |
| External stress test only | 1,829 — 840 real + 989 GPT-4 | MAiDE-up English (`data/external/maide_up_english.csv`), Booking.com domain |

The 3,184 labelled rows span 20 hotels. Split with `GroupShuffleSplit` by hotel
(seed 42, test 0.2): 2,548 train (16 hotels) and 636 test (319 human, 317 AI)
from 4 hotels the model never saw (`affinia`, `allegro`, `palmer`, `sofitel`).
The saved model is fit on the train split only.

**Model** — `FeatureUnion` of

1. word TF-IDF, 1–2 grams (27,964 features, weight 1.0),
2. `char_wb` TF-IDF, 3–5 grams (39,106 features, weight 0.7),
3. 20 handcrafted style features (`StandardScaler`, weight 1.0): sentence
   length mean/std/CV, word length, exclamation/question/comma/semicolon-dash/
   ellipsis rates, ALL-CAPS rate, contractions, digits, first/second person,
   type-token ratio, stopword rate, AI-cliché phrases, AI connectors, informal
   words and sentence-start variety,

→ `LogisticRegression(C=8, class_weight="balanced", solver="liblinear", max_iter=3000)`
— 67,090 features in total. Because the model is linear, each cue's push is
exact: transformed value × coefficient.

**Bands shown in the UI**

| P(AI) | Shown as |
|---|---|
| `< 0.35` | **Reads human-written** |
| `0.35 – 0.65` | **Mixed signals** |
| `>= 0.65` | **Likely AI-generated** — a signal for human review, not proof of authorship |

**Held-out results (636 reviews, 4 unseen hotels)** — `reports/ai_metrics.json`

| Threshold | Accuracy | Precision (AI) | Recall (AI) | F1 (AI) | Human wrongly crossed | ROC-AUC |
|---|---|---|---|---|---|---|
| 0.35 | 0.915 | 0.879 | 0.962 | 0.919 | 13.2% | 0.978 |
| **0.50** (default cut-off) | **0.917** | 0.905 | 0.931 | **0.918** | 9.7% | **0.978** |
| **0.65** (start of "Likely AI-generated") | 0.914 | **0.955** | 0.868 | 0.909 | **4.1%** | 0.978 |

Band counts on the 636 test reviews: of 319 actual-human reviews, 277 landed
in human / 29 mixed / 13 AI; of 317 actual-AI reviews, 275 landed in AI / 30
mixed / 12 human. At 0.65, human crossing was 4.4% for deceptive paid reviews
and 3.8% for truthful reviews; AI recall was 93.8% for GPT-3 and 79.6% for
Llama.

**Robustness and honest limits**

- *Paraphrased GPT-3* (799 reviews): recall at 0.65 is 95.7% (median P(AI)
  0.984) — reassuring, but these are automatic T5 paraphrases of the same
  hotel prompts, not human-edited AI text.
- *External MAiDE-up English* (Booking.com real vs GPT-4): at 0.50 accuracy
  0.660, F1(AI) 0.741, ROC-AUC 0.639; at 0.65, 55.5% of real reviews crossed
  the band while GPT-4 recall was 81.3%. **This detector is tuned to this
  hotel-review dataset, not a universal AI detector** — show it as a signal,
  never as proof of authorship, and retrain per domain.
- *Ablation*: `tfidf_only` F1 0.930 / AUC 0.986 / 2.8% human crossed at 0.65;
  `style_only` F1 0.773 / AUC 0.871 / 14.7%; chosen `tfidf + style` F1 0.918 /
  AUC 0.978 / 4.1%. The saved model keeps the 20 readable style cues so the UI
  can give exact cue-level explanations; the pure TF-IDF variant was slightly
  stronger on held-out F1, which is reported honestly.
- *Rejected LM-surprisal branch*: adding a trigram `NGramSurprisal` branch
  dropped F1 to 0.867 and raised human crossing at 0.65 to 23.5% (it relied on
  hotel-vocabulary overlap and hurt unseen-hotel generalisation). The class is
  kept in `ai_text_features.py` for reproducibility only; it is **not** in
  `models/ai_text.joblib`.
- *Length shortcut*: adding log word count and sentence count looked better on
  held-out F1 (0.949) but collapsed external MAiDE-up AUC to ~0.51, so those
  features were excluded.
- *No deep learning at runtime*: no torch/transformers in
  `requirements.txt`; only scikit-learn/joblib. It can miss other LLMs or
  human-edited AI text, and can mistake polished human writing for AI.

**How it appears in the app**

On the Analyse tab, below the paid/fake verdict, a separate section titled
"AI-written review signal" (with a `SEPARATE SIGNAL` badge) shows highlighted
AI-leaning cues, the `P(AI)` card with gauge and bands, "What drove the AI
signal" (exact cue contributions), a sentence-level strip and a reliability
caption with the held-out and external-corpus limits. The reviewer scorecard
adds **Avg AI score** (over scored rows only; "—" if none) and the review list
shows `AI 0.xx` / `AI —`. CSV export of confirmed reviewer IDs is unchanged.

**Retrain / reproduce the AI detector**

```powershell
# only if the raw files are missing (downloads public datasets):
.\.venv\Scripts\python.exe -X utf8 -m src.prepare_ai_data

# fits on the train split, evaluates, writes models/ai_text.joblib + reports/ai_metrics.json
.\.venv\Scripts\python.exe -X utf8 -m src.train_ai_detector
```

This script is separate from `src/train.py`: retraining the paid/fake model
never touches the AI model, and vice versa.

---

## 6. Project structure

```
Fake Review Detection 2.0/
├── app/streamlit_app.py     # glass UI: Analyse · Reviewer · Admin tabs
├── ai_text_features.py      # separate AI-written detector, style cues, bands, HTML builders
├── reviewer_features.py     # SQLite schema/migration, scorecard, reports, admin, HTML builders
├── src/
│   ├── config.py            # paths, constants
│   ├── data.py              # CSV loading, label normalisation, sanity checks
│   ├── features.py          # text cleaning + stylometric features
│   ├── train.py             # paid/fake pipeline, CV, evaluation, model saving
│   ├── predict.py           # paid/fake inference + per-feature explanations
│   ├── prepare_ai_data.py   # downloads/prepares the AI datasets (one-time)
│   ├── train_ai_detector.py # trains/evaluates the AI detector + ablation + robustness
│   └── sample_data.py       # synthetic demo set (smoke tests only)
├── api/main.py              # FastAPI: /health, /predict (v1 paid/fake model)
├── tests/
│   ├── test_pipeline.py           # 18 original tests
│   ├── test_reviewer_features.py  # 37 tests for the 2.0 reviewer workflow
│   └── test_ai_text_features.py   # 22 tests for the AI-written signal
├── data/                    # datasets (see data/README.md); raw data is gitignored
├── models/                  # baseline.joblib + ai_text.joblib committed; others ignored
├── reports/                 # metrics.json, ai_metrics.json, confusion matrix
├── docs/                    # 2.0 presentation (10 slides)
├── run_ui.bat               # double-click: sets up .venv and starts the 2.0 UI
├── test_model.bat           # double-click: terminal demo for the paid/fake model
├── START_HERE.md            # beginner / double-click guide
└── reviewer.db              # created at runtime, gitignored
```

## 7. Design choices you must be able to explain

- **TF-IDF + linear model, not deep learning.** With 1-2k labelled reviews, a
  linear model on sparse n-grams is competitive and far less overfitting-prone.
  It also gives exact per-feature explanations (`tfidf × coefficient`), which a
  fine-tuned transformer cannot.
- **Word *and* character n-grams.** Word n-grams catch phrases
  ("best hotel ever"); char n-grams catch punctuation habits ("!!!") and
  survive typos and morphology.
- **`sublinear_tf=True`.** Dampens repeated words so one repeated phrase cannot
  dominate the vector.
- **`class_weight="balanced"`.** Protects against majority-class bias.
- **`C=4`.** Chosen via quick sweep on the validation fold; document your sweep.
- **Split discipline.** Stratified split, fixed seed, CV on the training portion
  only — test data is untouched until final evaluation. Mention leakage:
  duplicates are dropped, and if you use Ott, split **by hotel** (reviews of the
  same hotel leak style). The AI-written signal follows the same rule:
  `GroupShuffleSplit` by hotel, so every test review comes from a hotel the
  model never saw.
- **Two signals, never one blended score.** Paid/fake and AI-written answer
  different questions (promotional deception vs LLM style). A single blended
  number would hide which question was answered and break the exact
  explanations, so 2.0 stores `p_fake` and `ai_prob` separately and shows both.
- **AI signal: no length features, no LM-surprisal branch.** Length features
  created a shortcut that collapsed cross-domain AUC (~0.51), and a trigram
  surprisal branch overfit hotel vocabulary (F1 0.867, 23.5% human crossing at
  0.65). Both were tested and excluded after ablation — see section 5.2.

---

## 8. Suggested timeline (6 weeks)

| Week | Deliverable |
|---|---|
| 1 | Literature skim (Ott 2011, Jindal & Liu 2008), dataset downloaded, EDA notebook (class balance, length distributions, top n-grams per class) |
| 2 | Baseline pipeline + honest evaluation metrics + confusion matrix |
| 3 | Feature/ablation experiments; error analysis of 30 misclassified reviews |
| 4 | Explanation layer, FastAPI endpoint, Streamlit UI |
| 5 | Extensions: stylometric hybrid **or** LLM-generated review detection (see below) |
| 6 | Report, slides, demo video, viva prep |

---

## 9. Report outline (typical minor-project format)

1. **Introduction** — problem, motivation, why fake reviews matter (platform trust, sellers gaming ratings)
2. **Literature survey** — Ott et al. 2011 (deceptive opinion spam), Jindal & Liu 2008 (review spam types), one recent transformer paper
3. **Problem statement & objectives** — binary classification + explainability
4. **Methodology** — dataset, preprocessing, features, model, evaluation protocol
5. **Implementation** — architecture diagram, module description, API/UI screenshots
6. **Results & discussion** — metrics table, ablations, confusion matrix, error analysis with real misclassified examples
7. **Limitations & future work**
8. **Conclusion**, references, appendix (code structure, how to run)

## 10. Viva questions you will probably get

- *Why not BERT?* → Dataset size, overfitting risk, need for per-feature explanations, CPU-only constraint. (Then say you *did* consider DistilBERT and what it would cost.)
- *How do you know it isn't just learning review length?* → Ablate length: mask it by truncating/padding, or train word-only vs char-only, and report the drop.
- *What if a fake review is well written?* → It will be missed; text alone is insufficient. That is why the output is framed as a *signal*.
- *Is your test set really unseen?* → Stratified split + fixed seed, CV only on train, duplicates removed, split by hotel for Ott.
- *What does P(fake)=0.7 mean?* → Not "70% chance it's fake". It is the model's calibrated-ish score; check calibration before interpreting as probability.
- *Cross-domain?* → Train on hotels, test on restaurants; performance drops. This is a known result and a good extension to measure. We measured it for the AI signal too: on MAiDE-up Booking.com vs GPT-4, F1 is 0.741 and AUC 0.639 — a drop from 0.918 F1 on unseen hotels, which is why we call it domain-tuned.
- *Is the AI score part of the fake probability?* → No. It is a separate model (`ai_text_features.py`), stored in its own nullable column `ai_prob`, shown in its own card, and never used in `P(fake)`, `flagged` or the suspicion formula. The two answer different questions.
- *Can you prove a review was written by ChatGPT?* → No. It is a statistical style signal, not authorship proof. On the held-out hotels, 4.1% of human reviews crossed the 0.65 "likely AI" band, and 55.5% of real reviews crossed it on the external MAiDE-up corpus. Other LLMs or human-edited AI text can be missed.
- *Why C = 8 and bands 0.35 / 0.65 for the AI signal?* → C was picked from a small sweep on the validation setup; 0.65 is the start of the "Likely AI-generated" band because at that threshold 95.5% of flagged reviews were AI and only 4.1% of human reviews crossed it on the held-out hotels (0.50 cuts in the middle for F1). The full sweep is in `reports/ai_metrics.json`.

## 11. Limitations (be the first to say these)

- **Label quality**: "deceptive" labels come from paid writers, not ground truth from platforms.
- **Domain shift**: hotel reviews ≠ electronics reviews; vocabulary and style differ.
- **Adversarial drift**: once people know the features, they change them.
- **AI-written signal limits**: it is trained on GPT-3 + Llama hotel reviews (TF-IDF + 20 style cues). It can miss other LLMs or human-edited AI text, and it can mistake polished human writing for AI. On unseen hotels 4.1% of human reviews crossed the 0.65 band; on the external MAiDE-up corpus (Booking.com real vs GPT-4) F1 is 0.741, AUC 0.639 and 55.5% of real reviews crossed 0.65. A trigram LM-surprisal branch was tested and dropped (F1 0.867). Treat `P(AI)` as a clue for a human, never as proof of authorship.
- **Not proof.** Never auto-delete a review or punish a reviewer based on either score. Human-in-the-loop.

## 12. Extensions (implemented in 2.0 and ideas for next)

1. **Stylometric hybrid** — append the features from `src/features.py` to the
   TF-IDF matrix with `scipy.sparse.hstack`, measure the delta. Cheap, concrete.
   (The AI signal already uses 20 style features in this way.)
2. **LLM-generated review detection** — **implemented in 2.0** as the separate
   AI-written signal (section 5.2). Next: robustness to more LLMs and
   humanised/paraphrased text, calibration, per-domain retraining. (An earlier
   perplexity/surprisal variant using a trigram LM was tested and dropped.)
3. **Cross-domain evaluation** — train on hotels, test on restaurants/products.
   The external MAiDE-up test is a first step; a systematic per-domain study is
   still open.
4. **Reviewer-level aggregation** — **implemented in 2.0** as anonymous
   reviewer scorecards, reports with auto-attached evidence and a PIN-protected
   admin queue. Next: multi-admin accounts with hashed passwords and a
   `reviewed_by` audit trail, and a hosted database for deployment.
5. **Calibration + threshold tuning** — reliability curves and per-domain
   threshold tuning; `reports/ai_metrics.json` already records the 0.35 / 0.50
   / 0.65 sweep.

---

## Common issues

| Symptom | Fix |
|---|---|
| `python` not recognised | Use `py` (Windows launcher) or activate `.venv` first |
| `FileNotFoundError: No model at ...` | Run `py -m src.sample_data` then `py -m src.train --data data/sample_reviews.csv` |
| `The separate AI-written model is not loaded` | Rebuild it: `.\.venv\Scripts\python.exe -X utf8 -m src.train_ai_detector` (needs `data/raw/chotipy.csv`, `data/raw/op_spam_ai_reviews.csv`, `data/external/maide_up_english.csv`; run `-m src.prepare_ai_data` if missing). The rest of the app still works without it. |
| Admin PIN rejected | Local demo fallback is `1234`; set `ADMIN_PIN` in `.streamlit/secrets.toml` or the environment. Restart the app after changing it. |
| `Unrecognised label value(s)` | Your dataset uses other words; map them in `src/data.py` → `_LABEL_ALIASES` |
| Metrics look too good (≈1.00) | Almost certainly template/synthetic data or train-test leakage. Check duplicates and split |
| `UnicodeDecodeError` reading CSV | Re-save the CSV as UTF-8 (pandas: `df.to_csv(path, encoding="utf-8")`) |

## Ethics

Fake-review detection affects real sellers and reviewers. Use it for research
and flagging-with-human-review, never for automated punishment. Do not publish
a dataset of named individuals' reviews. State your dataset's licence in the report.
