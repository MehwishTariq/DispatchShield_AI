"""Incident input and briefing report data types."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Optional, Union


MediaInput = Union[str, Path]


@dataclass(frozen=True)
class IncidentPayload:
    """Input media and metadata received for one incident."""

    audio: Optional[MediaInput] = None
    image: Optional[MediaInput] = None
    text: Optional[str] = None
    metadata: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class RawFeaturePayload:
    """Model features with explicit optional audio and vision attributes."""

    transcript: Optional[str] = None
    distress_level: Optional[object] = None
    distress_confidence: Optional[object] = None
    distress_probabilities: Optional[object] = None
    severity: Optional[object] = None
    severity_label: Optional[object] = None
    vision_confidence: Optional[object] = None
    confidence: Optional[object] = None
    text: Optional[str] = None
    extra_features: Mapping[str, object] = field(default_factory=dict)

    # Flatten the typed fields together with model-specific extra features.
    def as_dict(self) -> dict[str, object]:
        """Return all extracted attributes as a mapping for scoring/reporting."""
        features = dict(self.extra_features)
        features.update(
            {
                "transcript": self.transcript,
                "distress_level": self.distress_level,
                "distress_confidence": self.distress_confidence,
                "distress_probabilities": self.distress_probabilities,
                "severity": self.severity,
                "severity_label": self.severity_label,
                "vision_confidence": self.vision_confidence,
                "confidence": self.confidence,
                "text": self.text,
            }
        )
        return features


@dataclass(frozen=True)
class PriorityPrediction:
    """Predicted priority tier and its classifier probability."""

    priority_probability: float
    priority_tier: str


@dataclass(frozen=True)
class BriefingReport:
    """Final prioritized incident summary."""

    summary: str
    priority_probability: float
    details: Mapping[str, object]
    priority_tier: str = "P4"
    requires_human_dispatcher_review: bool = False
