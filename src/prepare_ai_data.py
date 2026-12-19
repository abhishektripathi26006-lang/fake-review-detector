"""Download and prepare the AI-generated review datasets (one-time / reproducible).

Run from the project root:
    .venv/Scripts/python.exe -m src.prepare_ai_data

Outputs
-------
data/raw/op_spam_ai_reviews.csv
    AI-generated hotel reviews of the same 20 Chicago hotels as the Ott corpus.
    Source: https://github.com/dbuscaldi/op_spam_AI  (CC BY-NC-SA 3.0)
    generator: gpt3 | llama  (main)   paraphrased_gpt3  (robustness check)
data/external/maide_up_english.csv
    External cross-corpus benchmark: 1,000 real Booking.com hotel reviews and
    1,000 GPT-4 generated fake hotel reviews (English).
    Source: https://github.com/MichiganNLP/multilingual_reviews_deception
    Paper: Ignat, Xu & Mihalcea, "MAiDE-up: Multilingual Deception Detection of
    AI-generated Hotel Reviews", NAACL 2025 Findings.  (MIT licence)

The existing human corpus (data/raw/chotipy.csv) is not modified.
"""

from __future__ import annotations

import argparse
import io
import re
import zipfile
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
OP_SPAM_AI_ZIP = "https://github.com/dbuscaldi/op_spam_AI/archive/refs/heads/main.zip"
MAIDE_BASE = (
    "https://raw.githubusercontent.com/MichiganNLP/multilingual_reviews_deception/"
    "master/data/"
)
MAIDE_FILES = {
    0: "real_reviews/real_English.csv",
    1: "generated_reviews/generated_English_reviews.csv",
}
_FNAME = re.compile(r"^[a-z]+_([a-z]+)_[0-9]+\.txt$")


def _download(url: str, timeout: int = 120) -> bytes:
    last_error: Exception | None = None
    for _ in range(3):
        try:
            r = requests.get(url, timeout=timeout)
            r.raise_for_status()
            return r.content
        except Exception as exc:  # pragma: no cover - network dependent
            last_error = exc
    raise RuntimeError(f"Could not download {url}: {last_error}")


def prepare_op_spam_ai(out_path: Path) -> pd.DataFrame:
    outer = zipfile.ZipFile(io.BytesIO(_download(OP_SPAM_AI_ZIP)))
    rows: list[dict] = []
    for outer_name in outer.namelist():
        if not outer_name.endswith(".zip"):
            continue
        inner = zipfile.ZipFile(io.BytesIO(outer.read(outer_name)))
        stem = Path(outer_name).stem  # generated_GPT3_positive / paraphrased / ...
        parts = stem.lower().split("_")
        if parts[0] == "generated":
            generator, polarity = parts[1], parts[2]
        elif parts[0] == "paraphrased":
            generator, polarity = "paraphrased_gpt3", ""
        else:
            continue
        for name in inner.namelist():
            base = name.rsplit("/", 1)[-1]
            if not base.endswith(".txt") or base.startswith("._") or "__MACOSX" in name:
                continue
            m = _FNAME.match(base)
            if not m:
                continue
            text = inner.read(name).decode("utf-8", errors="replace").strip()
            text = re.sub(r"\s+", " ", text)
            if parts[0] == "paraphrased":
                pol = "negative" if "negative" in name.lower() else "positive"
            else:
                pol = polarity
            rows.append(
                {
                    "text": text,
                    "hotel": m.group(1),
                    "generator": generator,
                    "polarity": pol,
                    "words": len(text.split()),
                }
            )
    df = pd.DataFrame(rows).drop_duplicates(subset=["text"]).reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


def _join_review(row: pd.Series) -> str:
    parts = []
    for col in ("Upside_Review", "Downside_Review"):
        val = row.get(col)
        if isinstance(val, str) and val.strip() and val.strip().lower() != "nan":
            parts.append(re.sub(r"\s+", " ", val.strip()))
    return " ".join(parts).strip()


def prepare_maide_up(out_path: Path) -> pd.DataFrame:
    frames = []
    for label, rel in MAIDE_FILES.items():
        raw = pd.read_csv(io.BytesIO(_download(MAIDE_BASE + rel)))
        for _, row in raw.iterrows():
            text = _join_review(row)
            if not text:
                continue
            frames.append(
                {
                    "text": text,
                    "label": label,  # 0 = real Booking.com review, 1 = GPT-4 generated
                    "generator": "booking_real" if label == 0 else "gpt4",
                    "hotel": str(row.get("Hotel Name", "") or ""),
                    "city": str(row.get("City Name", "") or ""),
                    "sentiment": str(row.get("Sentiment", "") or ""),
                    "words": len(text.split()),
                }
            )
    df = pd.DataFrame(frames).drop_duplicates(subset=["text"]).reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare AI-generated review datasets.")
    parser.add_argument("--force", action="store_true", help="rebuild files even if they exist")
    args = parser.parse_args()

    op_path = ROOT / "data" / "raw" / "op_spam_ai_reviews.csv"
    maide_path = ROOT / "data" / "external" / "maide_up_english.csv"

    if args.force or not op_path.exists():
        df = prepare_op_spam_ai(op_path)
        print(f"wrote {op_path.relative_to(ROOT)}  rows={len(df)}")
        print("  generators:", df["generator"].value_counts().to_dict())
        print("  by hotel:", df["hotel"].nunique(), "hotels")
        print("  word stats:", df["words"].describe().round(1).to_dict())
    else:
        print(f"exists {op_path.relative_to(ROOT)} (use --force to rebuild)")

    if args.force or not maide_path.exists():
        df = prepare_maide_up(maide_path)
        print(f"wrote {maide_path.relative_to(ROOT)}  rows={len(df)}")
        print("  generators:", df["generator"].value_counts().to_dict())
        print("  word stats:", df["words"].describe().round(1).to_dict())
    else:
        print(f"exists {maide_path.relative_to(ROOT)} (use --force to rebuild)")


if __name__ == "__main__":
    main()
