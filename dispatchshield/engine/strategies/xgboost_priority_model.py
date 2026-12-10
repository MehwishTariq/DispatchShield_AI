"""XGBoost classifier for emergency fire dispatch prioritization."""

from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from dispatchshield.domain.results import PriorityPrediction
from dispatchshield.engine.strategies.priority_strategy import PriorityStrategy
from dispatchshield.utilities import distress_level_code, normalized_feature


MODEL_PATH = (
    Path(__file__).resolve().parent
    / "priority_predictor_model"
    / "xgb_fire_priority_model.json"
)
FEATURE_COLUMNS = (
    "severity",
    "vision_confidence",
    "distress_level",
    "distress_confidence",
)
CLASS_INDEX_TO_PRIORITY = {0: "P1", 1: "P2", 2: "P3", 3: "P4"}


class XGBoostPriorityModel(PriorityStrategy):
    """Predict priority tiers from audio and vision features with XGBoost."""

    # Load the bundled classifier artifact for subsequent predictions.
    def __init__(self) -> None:
        self._model = XGBClassifier()
        self._model.load_model(MODEL_PATH)

    # Build the ordered feature row and map its highest probability to a tier.
    def predict(self, features: Mapping[str, object]) -> PriorityPrediction:
        """Return the classifier's predicted tier and its probability."""
        distress_code = distress_level_code(features.get("distress_level"))
        feature_row = {
            "severity": normalized_feature(
                features, "severity", allow_missing=True
            ),
            "vision_confidence": normalized_feature(
                features, "vision_confidence", allow_missing=True
            ),
            "distress_level": (
                np.nan if distress_code is None else distress_code
            ),
            "distress_confidence": normalized_feature(
                features, "distress_confidence", allow_missing=True
            ),
        }
        frame = pd.DataFrame([feature_row], columns=FEATURE_COLUMNS)
        probabilities = self._model.predict_proba(frame)
        if probabilities.shape != (1, len(CLASS_INDEX_TO_PRIORITY)):
            raise RuntimeError(
                "Priority model must return probabilities for all four classes."
            )
        class_probabilities = probabilities[0]
        if (
            not np.isfinite(class_probabilities).all()
            or ((class_probabilities < 0) | (class_probabilities > 1)).any()
        ):
            raise RuntimeError("Priority model returned invalid class probabilities.")

        class_index = int(np.argmax(class_probabilities))
        priority = CLASS_INDEX_TO_PRIORITY.get(class_index)
        if priority is None:
            raise RuntimeError(f"Priority model returned unknown class {class_index!r}.")
        return PriorityPrediction(
            priority_probability=float(class_probabilities[class_index]),
            priority_tier=priority,
        )
