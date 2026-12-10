"""Typed JSON representation of generated briefing reports."""

from typing import Literal, NotRequired, Optional, TypedDict


class AudioReportJSON(TypedDict, total=False):
    """JSON fields for audio-derived report details."""

    distress_level: object
    distress_confidence_percent: float
    distress_probabilities_percent: Optional[dict[str, Optional[float]]]


class VisionReportJSON(TypedDict, total=False):
    """JSON fields for vision-derived report details."""

    severity_percent: float
    severity_label: object
    vision_confidence_percent: float


class TextReportJSON(TypedDict):
    """JSON fields for source text and NLP-extracted incident details."""

    source: Literal["transcription", "direct_text"]
    raw_text: str
    incident_type: NotRequired[
        Literal["structural_fire", "wildfire", "smoke_gas", "other", "unknown"]
    ]
    setting: NotRequired[Literal["indoor", "outdoor", "unknown"]]
    location_mentions: NotRequired[list[str]]
    trapped: NotRequired[Literal["Yes", "No", "N/A"]]
    injuries: NotRequired[Literal["Yes", "No", "N/A"]]
    urgent_cues: NotRequired[list[str]]


class BriefingReportJSON(TypedDict):
    """Top-level JSON structure returned for a briefing report."""

    audio: AudioReportJSON
    vision: VisionReportJSON
    priority_probability_percent: float
    priority_tier: str
    requires_human_dispatcher_review: bool
    text: NotRequired[TextReportJSON]
