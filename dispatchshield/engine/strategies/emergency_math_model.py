"""Deterministic emergency priority scoring strategy."""

from typing import Mapping

from dispatchshield.engine.strategies.priority_strategy import PriorityStrategy
from dispatchshield.utilities import normalized_feature


class EmergencyMathModel(PriorityStrategy):
    """Assigns a normalized score from distress and visual severity tiers."""

    _PRIORITY_SCORES = {
        "P1": 1.0,
        "P2": 0.75,
        "P3": 0.5,
        "P4": 0.25,
    }

    def score(self, features: Mapping[str, object]) -> float:
        tier = self.priority_tier(features)
        return self._PRIORITY_SCORES[tier]

    def priority_tier(self, features: Mapping[str, object]) -> str:
        distress = features.get("distress_level")
        if isinstance(distress, str):
            distress = distress.strip().casefold()
        elif distress is not None:
            raise ValueError("Distress level must be Low, Medium, or High.")
        if distress not in (None, "low", "medium", "high"):
            raise ValueError("Distress level must be Low, Medium, or High.")

        visual_value = features.get("severity")
        visual = (
            normalized_feature(features, "severity")
            if visual_value is not None
            else None
        )

        if distress == "high" or (visual is not None and visual >= 0.80):
            return "P1"
        if distress == "medium" and visual is not None and visual >= 0.50:
            return "P2"
        if distress == "high" and visual is not None and 0.50 <= visual < 0.80:
            return "P2"
        if distress == "medium" and visual is not None and 0.50 <= visual < 0.80:
            return "P3"
        if distress == "low" and (visual is None or visual < 0.50):
            return "P4"
        if distress == "medium":
            return "P2" if visual is None else "P3"
        if distress == "low":
            return "P3" if visual is not None and visual >= 0.50 else "P4"
        if visual is not None:
            return "P3" if visual >= 0.50 else "P4"
        return "P4"
