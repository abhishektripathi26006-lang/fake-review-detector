"""Score a few sample reviews and print the explanation.

Run from the project root:
    py examples/try_it.py
or just double-click test_model.bat
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.predict import FakeReviewDetector  # noqa: E402

# The first two are real reviews from the Ott et al. Deceptive Opinion Spam
# corpus that the model was trained on. The third shows what happens when a
# review is too short to judge.
REVIEWS = [
    (
        "Real deceptive review (Ott corpus)",
        "The stay at the Hilton Chicago definetely felt like a vacation. Sleeping in "
        "that big wonderful bed felt like I was at home! The accommodations and hotel "
        "are beautiful. I especially enjoyed the gym. The staff was friendly and "
        "helpful. I would reccommend this Hotel to anyone who is looking for a home "
        "away from home.",
    ),
    (
        "Real truthful review (Ott corpus)",
        "Triple A rate with upgrade to view room was less than $200 which also "
        "included breakfast vouchers. Had a great view of river, lake, Wrigley Bldg. "
        "& Tribune Bldg. Most major restaurants, Shopping, Sightseeing attractions "
        "within walking distance. Large room with a very comfortable bed.",
    ),
    (
        "Short and vague (the app refuses to judge this)",
        "i like the hospitality of this hotel",
    ),
]

BAND_LABEL = {
    "genuine": "LOOKS GENUINE",
    "unclear": "NOT SURE",
    "fake": "LIKELY FAKE",
}


def main() -> None:
    detector = FakeReviewDetector()
    print("=" * 74)
    print(f"model: {detector.model_path}")
    print(f"decision threshold: {detector.threshold:.2f}")
    print("=" * 74)

    for title, text in REVIEWS:
        result = detector.predict(text, top_k=5)
        words = len(text.split())
        print(f"\n{title}")
        if words < 10:
            print(f"  verdict      : NOT JUDGED (only {words} words)")
        else:
            print(f"  verdict      : {BAND_LABEL[result.band]}")
        print(f"  P(fake)      : {result.probability_fake:.1%}")
        print(f"  words        : {words}")
        reasons = ", ".join(
            f"{f['feature']} ({f['contribution']:+.2f})" for f in result.top_features
        )
        print(f"  top features : {reasons or 'none'}")

    print("\n" + "=" * 74)
    print("'+' pushes towards fake, '-' pushes towards genuine.")
    print("Looks genuine: P(fake) < 0.50 | Not sure: 0.50 to threshold")
    print("For the interactive UI: double-click run_ui.bat")
    print("=" * 74)


if __name__ == "__main__":
    main()
