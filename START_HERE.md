# ▶ START HERE

The trained model is **already included** (`models/baseline.joblib`), so you can
test predictions immediately. You only need to install the Python libraries.

## Easiest way — no terminal needed

1. Extract `fake-review-detector.zip`
2. Double-click **`run_ui.bat`**
   → installs everything on first run (2-3 min, needs internet), then opens the
   demo UI in your browser at http://localhost:8501
3. Double-click **`test_model.bat`** to score 3 sample reviews in a terminal window

Requires Python 3.10+ installed (python.org, tick "Add python.exe to PATH").
If Windows shows a SmartScreen warning: **More info → Run anyway**.

Everything below is the manual / VS Code route, if you prefer it.

---

## Manual setup (VS Code)

### 1. Open the folder in VS Code

1. Extract `fake-review-detector.zip` somewhere simple, e.g. `D:\projects\`
2. VS Code → **File → Open Folder…** → select the `fake-review-detector` folder
3. Open a terminal: **Terminal → New Terminal** (or `` Ctrl+` ``)

### 2. Select the Python interpreter

`Ctrl+Shift+P` → **Python: Select Interpreter** → pick the one ending in
`\.venv\Scripts\python.exe` (create it in step 3 if you don't see it yet, then
re-select).

### 3. Create the environment and install (once)

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If activation is blocked by policy, run once:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> Use the **activated** environment (prompt shows `(.venv)`) for every command
> below. If `py` is not found on Windows, try `python`.

### 4. Verify everything works

```powershell
py -m pytest -q
```

Expected: `18 passed`.

Then score a few reviews right in the terminal:

```powershell
py examples\try_it.py
```

It prints the verdict, the probability, and the words that pushed the decision.

### 5. Demo UI (best for your presentation)

```powershell
streamlit run app/streamlit_app.py
```

Opens http://localhost:8501 — paste any review, click **Analyse review**.

The app gives one of four answers:

| Answer | Meaning |
|---|---|
| **Looks genuine** | wording reads like a normal customer |
| **Not sure** | suspicious and normal signals are too close — no verdict claimed |
| **Likely fake** | wording matches paid/promotional reviews (~97% precise) |
| **Too short to judge** | under 10 words — not enough signal to score |

There are "Try a genuine example" / "Try a suspicious example" buttons at the top.

### 6. REST API (optional)

```powershell
uvicorn api.main:app --reload
```

Open http://127.0.0.1:8000/docs → `POST /predict` → **Try it out**.

Or from the terminal:

```powershell
curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{\"text\":\"Best place ever!!! Five stars is not enough!\"}'
```

### 7. Retrain (optional)

```powershell
py -m src.train --data data/sample_reviews.csv --model models/demo.joblib
```

You should get roughly **0.96 accuracy** on the demo data.

Note the `--model models/demo.joblib`. The project refuses to overwrite the
deployed model (`models/baseline.joblib`) with the synthetic demo data — that
model is trained on the real corpus and is the one you show in your viva.

To retrain on the real corpus:

```powershell
py -m src.train --data data/raw/reviews.csv --group-by hotel
```

## Test reviews to try

**Should come out as "Likely fake"** — a real paid review from the corpus:

> The stay at the Hilton Chicago definetely felt like a vacation. Sleeping in that
> big wonderful bed felt like I was at home! The accommodations and hotel are
> beautiful. I especially enjoyed the gym. The staff was friendly and helpful. I
> would reccommend this Hotel to anyone who is looking for a home away from home.

**Should come out as "Looks genuine"** — a real customer review:

> Triple A rate with upgrade to view room was less than $200 which also included
> breakfast vouchers. Had a great view of river, lake, Wrigley Bldg. & Tribune
> Bldg. Most major restaurants, Shopping, Sightseeing attractions within walking
> distance. Large room with a very comfortable bed.

**Should come out as "Too short to judge"**:

> i like the hospitality of this hotel

Seven words is not enough for the model to say anything trustworthy, so the app
refuses instead of guessing.

## Important

`data/sample_reviews.csv` is **synthetic** (template-generated) — it exists so
the project runs out of the box. For your actual report, train on a real dataset
(Ott et al. Deceptive Opinion Spam Corpus). See `data/README.md` and `README.md`.

## Something broken?

| Error | Fix |
|---|---|
| `python` / `py` not recognised | Install Python 3.10+ from python.org (tick "Add to PATH") |
| `No model at ...` | You're in the wrong folder — `cd` into `fake-review-detector` |
| `ModuleNotFoundError: sklearn` | Virtualenv not activated, or `pip install -r requirements.txt` not run |
| `Activate.ps1 cannot be loaded` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| Port 8501 already in use | `streamlit run app/streamlit_app.py --server.port 8502` |
