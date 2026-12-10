"""Candidate labels and mention matching for incident text extraction."""

import re
from typing import ClassVar, Literal, Mapping


IncidentType = Literal[
    "structural_fire",
    "wildfire",
    "smoke_gas",
    "other",
    "unknown",
]
IncidentSetting = Literal["indoor", "outdoor", "unknown"]
ConditionStatus = Literal["Yes", "No", "N/A"]
ConditionField = Literal["trapped", "injuries"]
TextSource = Literal["transcript", "direct_text"]


class ZeroShotClassifierCandidates:
    """Provide candidate labels and text checks used by zero-shot extraction."""

    INCIDENT_CANDIDATES: ClassVar[dict[str, IncidentType]] = {
        "structural fire or building fire": "structural_fire",
        "wildfire or outdoor brush fire": "wildfire",
        "smoke or gas hazard": "smoke_gas",
        "other incident": "other",
    }
    SETTING_CANDIDATES: ClassVar[dict[str, IncidentSetting]] = {
        "indoor or inside a building": "indoor",
        "outdoor or outside": "outdoor",
    }
    CONDITION_CANDIDATES: ClassVar[dict[ConditionField, tuple[str, str]]] = {
        "trapped": (
            "people are trapped or cannot exit",
            "no one is trapped and everyone can exit",
        ),
        "injuries": (
            "someone is injured or burned",
            "no one is injured or burned",
        ),
    }
    URGENT_CANDIDATES: ClassVar[dict[str, tuple[str, str]]] = {
        "no fire trucks or response units on scene": (
            "no fire trucks or response units are on scene",
            "fire trucks or response units are already on scene",
        ),
        "fire spreading rapidly": (
            "the fire is spreading rapidly",
            "the fire is not spreading rapidly",
        ),
    }
    CONDITION_MENTION_PATTERNS: ClassVar[dict[ConditionField, re.Pattern[str]]] = {
        "trapped": re.compile(
            r"\btrap(?:ped|ping|s)?\b|"
            r"\bstuck\b|"
            r"\b(?:cannot|can't|unable to)\s+(?:get out|escape|exit)\b"
        ),
        "injuries": re.compile(
            r"\binjur(?:y|ies|ed)\b|"
            r"\bhurt\b|"
            r"\bburn(?:ed|s|ing)?\b|"
            r"\bwound(?:ed)?\b|"
            r"\bbleed(?:ing)?\b|"
            r"\bblood\b|"
            r"\bcasualt(?:y|ies)\b"
        ),
    }

    # Return stable labels mapped to the incident-type output values.
    def get_incident_candidates(self) -> Mapping[str, IncidentType]:
        """Return candidate labels for incident-type classification."""
        return self.INCIDENT_CANDIDATES

    # Return candidate labels mapped to the setting output values.
    def get_setting_candidates(self) -> Mapping[str, IncidentSetting]:
        """Return candidate labels for indoor/outdoor classification."""
        return self.SETTING_CANDIDATES

    # Return positive and negative candidate descriptions for a condition.
    def get_condition_candidates(self, field: ConditionField) -> tuple[str, str]:
        """Return candidates for trapped or injury classification."""
        return self.CONDITION_CANDIDATES[field]

    # Return urgent cue candidates and their opposite descriptions.
    def get_urgent_candidates(self) -> Mapping[str, tuple[str, str]]:
        """Return candidate pairs for urgent incident cues."""
        return self.URGENT_CANDIDATES

    # Check whether the source text explicitly mentions a condition.
    def is_condition_mentioned(self, text: str, field: ConditionField) -> bool:
        """Return whether text contains a recognized mention of the condition."""
        return self.CONDITION_MENTION_PATTERNS[field].search(text.casefold()) is not None

