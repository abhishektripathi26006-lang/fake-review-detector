"""Load a trained model and score individual reviews."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np

from .config import DEFAULT_MODEL
from .features import clean_text, stylometrics

# A score below this is reported as genuine. Between this and the decision
# threshold we report "unclear" rather than guessing: on the Ott corpus most
# errors land in that middle band.
GENUINE_BELOW = 0.50


def band_for(probability_fake: float, threshold: float) -> str:
    """Map a score to the three labels the UI shows.

    The threshold wins over the genuine band, so a deliberately low threshold
    still produces "fake" verdicts.
    """
    if probability_fake >= threshold:
        return "fake"
    if probability_fake < GENUINE_BELOW:
        return "genuine"
    return "unclear"


@dataclass
class Prediction:
    text: str
    label: str
    is_fake: bool
    probability_fake: float
    confidence: float
    threshold: float = 0.5
    band: str = "genuine"
    top_features: list[dict] = field(default_factory=list)
    stylometrics: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "is_fake": self.is_fake,
            "band": self.band,
            "probability_fake": self.probability_fake,
            "confidence": self.confidence,
            "threshold": self.threshold,
            "top_features": self.top_features,
            "stylometrics": self.stylometrics,
        }


class FakeReviewDetector:
    """Thin wrapper around the saved sklearn pipeline.

    Also exposes *why* a prediction was made: for a linear model, the
    contribution of each feature is just `tfidf_value * coefficient`.
    """

    def __init__(self, model_path: str | Path | None = None, threshold: float | None = None):
        path = Path(model_path or DEFAULT_MODEL)
        if not path.exists():
            raise FileNotFoundError(
                f"No model at {path}. Train one first:\n"
                f"  py -m src.sample_data\n"
                f"  py -m src.train --data data/sample_reviews.csv"
            )

        # Default 0.70 is deliberately strict: at this level the model is ~97%
        # precise when it calls something fake, so genuine reviews are rarely
        # accused. Override with the DECISION_THRESHOLD env var.
        env_threshold = os.getenv("DECISION_THRESHOLD")
        self.threshold = float(
            threshold if threshold is not None else (env_threshold or 0.70)
        )

        bundle = joblib.load(path)
        self.model_path = path
        if isinstance(bundle, dict) and "pipeline" in bundle:
            self.pipeline = bundle["pipeline"]
            self.meta = bundle.get("meta", {})
        else:  # tolerate a raw pickled estimator
            self.pipeline = bundle
            self.meta = {}

        self._feature_names = self.pipeline.named_steps["features"].get_feature_names_out()
        self._coef = self.pipeline.named_steps["clf"].coef_.ravel()

    # -- internals ---------------------------------------------------------

    @staticmethod
    def _pretty(name: str) -> str:
        # FeatureUnion names look like "word__best hotel" / "char__!!!"
        return name.split("__", 1)[-1]

    def explain(self, cleaned_text: str, top_k: int = 8) -> list[dict]:
        vec = self.pipeline.named_steps["features"].transform([cleaned_text])
        contributions = vec.toarray().ravel() * self._coef
        order = np.argsort(np.abs(contributions))[::-1]

        out: list[dict] = []
        for i in order:
            value = float(contributions[i])
            if value == 0.0 or len(out) >= top_k:
                break
            out.append(
                {
                    "feature": self._pretty(str(self._feature_names[i])),
                    "contribution": round(value, 4),
                    "direction": "fake" if value > 0 else "genuine",
                }
            )
        return out

    # -- public API --------------------------------------------------------

    def predict(self, text: str, top_k: int = 8, threshold: float | None = None) -> Prediction:
        if not str(text).strip():
            raise ValueError("Review text is empty.")

        cut = self.threshold if threshold is None else float(threshold)
        cleaned = clean_text(text)
        prob = float(self.pipeline.predict_proba([cleaned])[0, 1])
        is_fake = prob >= cut

        return Prediction(
            text=text,
            label="fake" if is_fake else "genuine",
            is_fake=is_fake,
            probability_fake=round(prob, 4),
            confidence=round(max(prob, 1 - prob), 4),
            threshold=cut,
            band=band_for(prob, cut),
            top_features=self.explain(cleaned, top_k=top_k),
            stylometrics=stylometrics(text),
        )

    def predict_many(self, texts: list[str], top_k: int = 0) -> list[Prediction]:
        return [self.predict(t, top_k=top_k) for t in texts]
