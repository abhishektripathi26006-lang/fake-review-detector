"""Synthetic review generator used for smoke tests and instant demos.

IMPORTANT: these reviews are template-generated. A model trained on them only
proves the pipeline works end to end. Real results need a real dataset
(see data/README.md).
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd

from .config import CATEGORY_COL, DATA_DIR, LABEL_COL, TEXT_COL

_PLACES = [
    "the hotel", "this restaurant", "the cafe", "that resort", "this place",
    "the guest house", "our room", "the spa", "this bakery", "the diner",
]
_DETAILS = [
    "the check-in took about ten minutes",
    "staff were friendly but clearly understaffed on Sunday",
    "room 214 had a broken lamp we reported twice",
    "the pasta arrived lukewarm and the sauce was watery",
    "breakfast buffet ran out of eggs by 9am",
    "parking is a five minute walk and costs twenty per night",
    "the bed was firm, which I personally liked",
    "wifi dropped repeatedly in the evenings",
    "we paid roughly eighty for two, which felt fair",
    "the bathroom fan was noisy all night",
]
_COMPLAINTS = [
    "Overall it was fine, though I would not rush back.",
    "Decent value, not spectacular. Three stars from me.",
    "I have had better for the money, but nothing went badly wrong.",
    "Service was slow, food was average, would probably try elsewhere next time.",
]
_PRAISE = [
    "I would stay here again if I am in the area.",
    "Reasonable price for what you get, and the staff tried hard.",
    "Nothing fancy, but clean and functional. Worked for one night.",
    "Good enough for a short trip; I would recommend it to a friend on a budget.",
]

_FAKE_OPENERS = [
    "OMG", "Absolutely", "Honestly", "Seriously", "WOW", "Let me tell you",
    "Trust me", "I have never", "This is by far",
]
_FAKE_SUPERLATIVES = [
    "the BEST", "the most AMAZING", "absolutely PERFECT", "utterly FLAWLESS",
    "the GREATEST", "truly INCREDIBLE", "simply UNBEATABLE",
]
_FAKE_FILLERS = [
    "you will not regret it", "every single person needs to go here",
    "I am a real customer and I loved every second",
    "five stars is not enough", "do yourself a favour and book now",
    "this place changed my life", "I cannot recommend it enough",
]


def _genuine_body(rng: random.Random) -> str:
    place = rng.choice(_PLACES)
    details = rng.sample(_DETAILS, k=rng.randint(2, 3))
    closing = rng.choice(_COMPLAINTS + _PRAISE)
    return f"I stayed at {place} last month. {details[0].capitalize()}, and {details[1]}. {closing}"


def _fake(rng: random.Random) -> str:
    place = rng.choice(_PLACES)
    opener = rng.choice(_FAKE_OPENERS)
    superlative = rng.choice(_FAKE_SUPERLATIVES)
    fillers = rng.sample(_FAKE_FILLERS, k=rng.randint(1, 2))
    bang = "!" * rng.randint(2, 5)
    # Half the "deceptive" reviews borrow concrete details from real ones,
    # which is exactly what makes the task hard in practice.
    detail = ""
    if rng.random() < 0.5:
        detail = f" {rng.choice(_DETAILS).capitalize()}."
    return (
        f"{opener}, {place} is {superlative}{bang} "
        f"{fillers[0].capitalize()}.{detail} {fillers[-1].capitalize()}."
    )


def _genuine(rng: random.Random) -> str:
    text = _genuine_body(rng)
    # Even honest reviewers sometimes gush a little.
    if rng.random() < 0.15:
        text += f" {rng.choice(_FAKE_SUPERLATIVES)}!"
    return text


def build_dataframe(
    n_per_class: int = 300, seed: int = 42, label_noise: float = 0.08
) -> pd.DataFrame:
    """Build a balanced synthetic dataset.

    `label_noise` flips a fraction of labels, mimicking real-world annotation
    noise. Without it the task is trivially separable and you get a fake 100%.
    """
    rng = random.Random(seed)
    rows = []
    for _ in range(n_per_class):
        rows.append({TEXT_COL: _genuine(rng), LABEL_COL: 0, CATEGORY_COL: "synthetic"})
        rows.append({TEXT_COL: _fake(rng), LABEL_COL: 1, CATEGORY_COL: "synthetic"})
    for row in rows:
        if rng.random() < label_noise:
            row[LABEL_COL] = 1 - row[LABEL_COL]
    rng.shuffle(rows)
    return pd.DataFrame(rows, columns=[TEXT_COL, LABEL_COL, CATEGORY_COL])


def main() -> None:
    parser = argparse.ArgumentParser(description="Write a synthetic demo dataset.")
    parser.add_argument("--out", default=str(DATA_DIR / "sample_reviews.csv"))
    parser.add_argument("--per-class", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise", type=float, default=0.08, help="fraction of flipped labels")
    args = parser.parse_args()

    df = build_dataframe(args.per_class, args.seed, label_noise=args.noise)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"wrote {len(df)} rows -> {out}")


if __name__ == "__main__":
    main()
