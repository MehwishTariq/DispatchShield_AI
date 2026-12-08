"""Reusable helpers shared across DispatchShield components."""

import math
from typing import Any, Mapping, Optional


def as_percentage(value: object) -> Optional[float]:
    """Convert a normalized numeric value to a percentage."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("Percentage values must be numeric or None.")
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Percentage values must be finite and between 0 and 1.")
    return round(float(value) * 100, 2)


def priority_tier_from_score(priority_score: float) -> str:
    """Map a normalized priority score to its P1-P4 tier."""
    if priority_score >= 0.875:
        return "P1"
    if priority_score >= 0.625:
        return "P2"
    if priority_score >= 0.375:
        return "P3"
    return "P4"


def normalized_feature(features: Mapping[str, object], name: str) -> float:
    """Read and validate a normalized numeric model feature."""
    value = features.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Priority features must include numeric '{name}'.")
    if not 0 <= value <= 1:
        raise ValueError(f"Priority feature '{name}' must be between 0 and 1.")
    return float(value)


def prepare_for_inference(model: Any, classifier: Any, device: str) -> None:
    """Place a model and classifier on the inference device and set eval mode."""
    model.to(device)
    model.eval()
    classifier.to(device)
    classifier.eval()
