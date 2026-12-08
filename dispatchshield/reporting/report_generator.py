"""Generates final incident briefing reports."""

from typing import Mapping

from dispatchshield.domain.results import BriefingReport
from dispatchshield.reporting.report_schemas import BriefingReportJSON
from dispatchshield.utilities import as_percentage, priority_tier_from_score


class ReportGenerator:
    """Build briefing reports and serialize them into the public JSON shape."""

    def generate(
        self,
        features: Mapping[str, object],
        priority_score: float,
    ) -> BriefingReport:
        """Create a briefing report from extracted features and priority."""
        summary_value = features.get("transcript") or features.get("text") or ""
        summary = str(summary_value).strip()
        if not summary:
            summary = "Incident processed; no text summary was available."
        return BriefingReport(
            summary=summary,
            priority_score=priority_score,
            details=dict(features),
            priority_tier=priority_tier_from_score(priority_score),
            requires_human_dispatcher_review=bool(
                features.get("requires_human_dispatcher_review", False)
            ),
        )

    @classmethod
    def to_dict(cls, report: BriefingReport) -> BriefingReportJSON:
        """Organize report fields by modality and convert normalized values to percent."""
        details = report.details
        modality_fields = {
            "transcript",
            "distress_level",
            "distress_confidence",
            "distress_probabilities",
            "severity",
            "severity_label",
            "vision_confidence",
            "confidence",
            "requires_human_dispatcher_review",
        }
        additional_details = {
            key: value
            for key, value in details.items()
            if key not in modality_fields and value is not None
        }
        probabilities = details.get("distress_probabilities")
        if probabilities is not None and not isinstance(probabilities, Mapping):
            raise TypeError("Distress probabilities must be a mapping or None.")
        probabilities_percent = (
            {
                str(label): as_percentage(probability)
                for label, probability in probabilities.items()
            }
            if isinstance(probabilities, Mapping)
            else None
        )

        return {
            "summary": report.summary,
            "audio": {
                "transcript": details.get("transcript"),
                "distress_level": details.get("distress_level"),
                "distress_confidence_percent": as_percentage(
                    details.get("distress_confidence")
                ),
                "distress_probabilities_percent": probabilities_percent,
            },
            "vision": {
                "severity_percent": as_percentage(details.get("severity")),
                "severity_label": details.get("severity_label"),
                "vision_confidence_percent": as_percentage(
                    details.get("vision_confidence")
                ),
            },
            "combined": {
                "confidence_percent": as_percentage(details.get("confidence")),
                "priority_score_percent": round(report.priority_score * 100, 2),
                "priority_tier": report.priority_tier,
                "requires_human_dispatcher_review": (
                    report.requires_human_dispatcher_review
                ),
            },
            "additional_details": additional_details,
        }
