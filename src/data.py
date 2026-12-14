"""Dataset loading, label normalisation and sanity checks."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import LABEL_COL, TEXT_COL

# Different datasets spell the labels differently. Map them all to 0/1.
#
# Common sources:
#   Ott et al. "Deceptive Opinion Spam"  -> truthful / deceptive
#   Salminen et al. (Kaggle)             -> OR (original) / CG (computer-generated) / GT (Google-translated)
#   Yelp / Amazon derived sets           -> genuine / fake, 0 / 1
_LABEL_ALIASES: dict[str, int] = {
    # fake side
    "1": 1,
    "fake": 1,
    "deceptive": 1,
    "deception": 1,
    "spam": 1,
    "spammer": 1,
    "cg": 1,
    "computer-generated": 1,
    "computer generated": 1,
    "machine": 1,
    # genuine side
    "0": 0,
    "genuine": 0,
    "truthful": 0,
    "true": 0,
    "real": 0,
    "original": 0,
    "human": 0,
    "or": 0,
    "gt": 0,  # Google-translated but human-written; drop these rows if you prefer.
}


def normalise_label(value: object) -> int | None:
    """Return 1 (fake), 0 (genuine) or None if the value is unrecognised."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value == 1:
            return 1
        if value == 0:
            return 0
        return None
    key = str(value).strip().lower()
    return _LABEL_ALIASES.get(key)


def load_dataset(
    path: str | Path,
    *,
    min_chars: int = 3,
    drop_duplicates: bool = True,
) -> pd.DataFrame:
    """Load a CSV with `text` and `label` columns (case-insensitive).

    Keeps an optional `category` column if present, which is handy for
    per-domain reporting (hotel vs restaurant, etc.).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)
    lookup = {c.strip().lower(): c for c in df.columns}

    missing = [c for c in (TEXT_COL, LABEL_COL) if c not in lookup]
    if missing:
        raise ValueError(
            f"{path.name} is missing column(s) {missing}. "
            f"Found: {list(df.columns)}. Expected at least 'text' and 'label'."
        )

    df = df.rename(columns={lookup[TEXT_COL]: TEXT_COL, lookup[LABEL_COL]: LABEL_COL})
    keep = [TEXT_COL, LABEL_COL]
    for optional in ("category", "hotel", "polarity", "source"):
        if optional in lookup:
            df = df.rename(columns={lookup[optional]: optional})
            keep.append(optional)

    df = df[keep].copy()
    df[TEXT_COL] = df[TEXT_COL].astype(str).str.strip()
    df = df[df[TEXT_COL].str.len() >= min_chars].copy()

    df["label_raw"] = df[LABEL_COL]
    df[LABEL_COL] = df[LABEL_COL].map(normalise_label)

    unknown = df.loc[df[LABEL_COL].isna(), "label_raw"].unique()
    if len(unknown):
        raise ValueError(
            f"Unrecognised label value(s): {list(unknown)[:10]}. "
            "Map them to fake/genuine (or 1/0) before training."
        )

    df[LABEL_COL] = df[LABEL_COL].astype(int)
    if drop_duplicates:
        df = df.drop_duplicates(subset=[TEXT_COL])
    df = df.reset_index(drop=True)

    if df.empty:
        raise ValueError(f"No usable rows after cleaning {path.name}.")

    return df


def dataset_summary(df: pd.DataFrame) -> dict:
    """Small dict of facts worth printing / putting in your report."""
    counts = df[LABEL_COL].value_counts().to_dict()
    n = len(df)
    fake = int(counts.get(1, 0))
    genuine = int(counts.get(0, 0))
    words = df[TEXT_COL].str.split().str.len()
    summary = {
        "n_samples": n,
        "n_fake": fake,
        "n_genuine": genuine,
        "balance_fake": round(fake / n, 4) if n else 0.0,
        "avg_words": round(float(words.mean()), 2) if n else 0.0,
        "median_words": float(words.median()) if n else 0.0,
    }
    if "category" in df.columns:
        summary["categories"] = df["category"].value_counts().to_dict()
    return summary
