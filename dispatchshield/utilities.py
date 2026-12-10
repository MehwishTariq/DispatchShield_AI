"""Reusable helpers shared across DispatchShield components."""

import math
from numbers import Real
from typing import Any, Mapping, Optional


_DISTRESS_LEVEL_CODES = {"low": 0, "medium": 1, "high": 2}


# Convert a normalized value into a percentage for report output.
def as_percentage(value: object) -> Optional[float]:
    """Convert a normalized numeric value to a percentage."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("Percentage values must be numeric or None.")
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Percentage values must be finite and between 0 and 1.")
    return round(float(value) * 100, 2)


# Validate and read a normalized feature, optionally representing absence as NaN.
def normalized_feature(
    features: Mapping[str, object],
    name: str,
    allow_missing: bool = False,
) -> float:
    """Read a normalized numeric feature, optionally preserving missing values."""
    value = features.get(name)
    if value is None:
        if allow_missing:
            return math.nan
        raise ValueError(f"Priority features must include numeric '{name}'.")
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"Priority features must include numeric '{name}'.")

    numeric_value = float(value)
    if math.isnan(numeric_value) and allow_missing:
        return numeric_value
    if not math.isfinite(numeric_value) or not 0 <= numeric_value <= 1:
        raise ValueError(
            f"Priority feature '{name}' must be finite and between 0 and 1."
        )
    return numeric_value


# Normalize supported distress labels or codes to the classifier's integer input.
def distress_level_code(value: object) -> Optional[int]:
    """Convert a distress label or class code to its model input code."""
    if value is None:
        return None
    if isinstance(value, str):
        code = _DISTRESS_LEVEL_CODES.get(value.strip().casefold())
        if code is not None:
            return code
    elif not isinstance(value, bool) and isinstance(value, Real):
        numeric_value = float(value)
        if math.isnan(numeric_value):
            return None
        if (
            math.isfinite(numeric_value)
            and numeric_value.is_integer()
            and int(numeric_value) in (0, 1, 2)
        ):
            return int(numeric_value)
    raise ValueError("Distress level must be Low, Medium, High, 0, 1, 2, or missing.")


# Honor an explicit device, or select CUDA when available and CPU otherwise.
def resolve_inference_device(device: Optional[str] = None) -> str:
    """Use an explicit device or select CUDA when it is available."""
    if device and device != "auto":
        return device

    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


# Validate and return the highest-ranked label from a classifier response.
def best_scored_label(response: Mapping[str, object]) -> tuple[str, float]:
    """Read and validate the top label and score from a classifier response."""
    labels = response.get("labels")
    scores = response.get("scores")
    if (
        not isinstance(labels, list)
        or not isinstance(scores, list)
        or not labels
        or len(labels) != len(scores)
        or not isinstance(labels[0], str)
        or isinstance(scores[0], bool)
        or not isinstance(scores[0], (float, int))
    ):
        raise ValueError("Classifier returned malformed labels or scores.")

    score = float(scores[0])
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Classifier score must be finite and between 0 and 1.")
    return labels[0], score


# Move both inference modules to the chosen device and switch them to eval mode.
def prepare_for_inference(model: Any, classifier: Any, device: str) -> None:
    """Place a model and classifier on the inference device and set eval mode."""
    model.to(device)
    model.eval()
    classifier.to(device)
    classifier.eval()
