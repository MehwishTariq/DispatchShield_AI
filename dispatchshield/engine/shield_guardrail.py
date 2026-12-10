"""Validate priority predictions and cross-modal safety signals."""

import math
from typing import MutableMapping, Optional

from dispatchshield.utilities import distress_level_code, normalized_feature


# Convert the vision label or normalized severity score to a shared class code.
def _severity_code(features: MutableMapping[str, object]) -> Optional[int]:
    severity_label = features.get("severity_label")
    if severity_label is not None:
        try:
            return distress_level_code(severity_label)
        except ValueError as error:
            raise ValueError(
                "Vision severity must be Low, Medium, High, or missing."
            ) from error

    severity = normalized_feature(features, "severity", allow_missing=True)
    if math.isnan(severity):
        return None
    return min(2, int(severity * 2 + 0.5))


class ShieldGuardrail:
    """Validates priority probabilities and flags conflicting modality signals."""

    # Validate model confidence and flag incidents when modality signals conflict.
    def verify(
        self,
        features: MutableMapping[str, object],
        priority_probability: float,
    ) -> None:
        if not math.isfinite(priority_probability) or not 0 <= priority_probability <= 1:
            raise ValueError("Priority probability must be finite and between 0 and 1.")

        distress_code = distress_level_code(features.get("distress_level"))
        severity_code = _severity_code(features)
        features["requires_human_dispatcher_review"] = (
            distress_code is None
            or severity_code is None
            or distress_code != severity_code
        )
