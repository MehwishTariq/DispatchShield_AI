"""Typed JSON representation of generated briefing reports."""

from typing import Optional, TypedDict


class AudioReportJSON(TypedDict):
    """JSON fields for audio-derived report details."""

    transcript: object
    distress_level: object
    distress_confidence_percent: Optional[float]
    distress_probabilities_percent: Optional[dict[str, Optional[float]]]


class VisionReportJSON(TypedDict):
    """JSON fields for vision-derived report details."""

    severity_percent: Optional[float]
    severity_label: object
    vision_confidence_percent: Optional[float]


class CombinedReportJSON(TypedDict):
    """JSON fields for combined confidence and priority results."""

    confidence_percent: Optional[float]
    priority_score_percent: float
    priority_tier: str
    requires_human_dispatcher_review: bool


class BriefingReportJSON(TypedDict):
    """Top-level JSON structure returned for a briefing report."""

    summary: str
    audio: AudioReportJSON
    vision: VisionReportJSON
    combined: CombinedReportJSON
    additional_details: dict[str, object]
