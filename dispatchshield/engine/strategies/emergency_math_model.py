"""Deterministic emergency priority scoring strategy."""

from typing import Mapping

from dispatchshield.engine.strategies.priority_strategy import PriorityStrategy


class EmergencyMathModel(PriorityStrategy):
    """Scores priority as the mean of normalized severity and urgency."""

    def score(self, features: Mapping[str, object]) -> float:
        severity = self._normalized_feature(features, "severity")
        urgency = self._normalized_feature(features, "urgency")
        return (severity + urgency) / 2

    @staticmethod
    def _normalized_feature(features: Mapping[str, object], name: str) -> float:
        value = features.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Priority features must include numeric '{name}'.")
        if not 0 <= value <= 1:
            raise ValueError(f"Priority feature '{name}' must be between 0 and 1.")
        return float(value)
