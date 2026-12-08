"""Validation guardrails for model confidence and priority scores."""

import math
from typing import MutableMapping


class ShieldGuardrail:
    """Validates scores and flags low-confidence predictions for human review."""

    def verify(self, features: MutableMapping[str, object], score: float) -> None:
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Priority score must be finite and between 0 and 1.")

        confidence = features.get("confidence")
        if confidence is not None and (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not math.isfinite(confidence)
            or not 0 <= confidence <= 1
        ):
            raise ValueError("Model confidence must be finite and between 0 and 1.")

        features["requires_human_dispatcher_review"] = (
            confidence is None or confidence < 0.65
        )
