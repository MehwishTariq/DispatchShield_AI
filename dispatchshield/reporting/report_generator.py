"""Generates final incident briefing reports."""

from typing import Mapping

from dispatchshield.domain.results import BriefingReport


class ReportGenerator:
    """Builds a briefing report from extracted features and priority."""

    def generate(
        self,
        features: Mapping[str, object],
        priority_score: float,
    ) -> BriefingReport:
        summary_value = features.get("transcript", features.get("text", ""))
        summary = str(summary_value).strip()
        if not summary:
            summary = "Incident processed; no text summary was available."
        return BriefingReport(
            summary=summary,
            priority_score=priority_score,
            details=dict(features),
        )
