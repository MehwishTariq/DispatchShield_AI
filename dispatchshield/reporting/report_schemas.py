"""Typed JSON representation of generated briefing reports."""

from typing import Literal, NotRequired, Optional, TypedDict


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


class BriefingReportJSON(TypedDict):
    """Top-level JSON structure returned for a briefing report."""

    summary: str
    audio: AudioReportJSON
    vision: VisionReportJSON
    priority_probability_percent: float
    priority_tier: str
    requires_human_dispatcher_review: bool
    additional_details: dict[str, object]
    source: NotRequired[Literal["whisper", "direct_text"]]
    incident_type: NotRequired[
        Literal["structural_fire", "wildfire", "smoke_gas", "other", "unknown"]
    ]
    setting: NotRequired[Literal["indoor", "outdoor", "unknown"]]
    location_mentions: NotRequired[list[str]]
    trapped: NotRequired[bool]
    injuries: NotRequired[bool]
    urgent_cues: NotRequired[list[str]]
    raw_text: NotRequired[str]
