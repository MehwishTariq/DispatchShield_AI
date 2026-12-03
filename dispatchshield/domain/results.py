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
class BriefingReport:
    """Final prioritized incident summary."""

    summary: str
    priority_score: float
    details: Mapping[str, object]
