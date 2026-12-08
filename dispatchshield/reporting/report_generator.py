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
        summary_value = features.get("transcript") or features.get("text") or ""
        summary = str(summary_value).strip()
        if not summary:
            summary = "Incident processed; no text summary was available."
        return BriefingReport(
            summary=summary,
            priority_score=priority_score,
            details=dict(features),
            priority_tier=self._priority_tier(priority_score),
            requires_human_dispatcher_review=bool(
                features.get("requires_human_dispatcher_review", False)
            ),
        )

    @staticmethod
    def _priority_tier(priority_score: float) -> str:
        if priority_score >= 0.875:
            return "P1"
        if priority_score >= 0.625:
            return "P2"
        if priority_score >= 0.375:
            return "P3"
        return "P4"
