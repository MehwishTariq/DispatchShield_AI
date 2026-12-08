"""Generates final incident briefing reports."""

from typing import Mapping

from dispatchshield.domain.results import BriefingReport, PriorityPrediction
from dispatchshield.reporting.report_schemas import BriefingReportJSON
from dispatchshield.utilities import as_percentage


class ReportGenerator:
    """Build briefing reports and serialize them into the public JSON shape."""

    def generate(
        self,
        features: Mapping[str, object],
        priority_prediction: PriorityPrediction,
    ) -> BriefingReport:
        """Create a briefing report from extracted features and priority."""
        summary_value = features.get("transcript") or features.get("text") or ""
        summary = str(summary_value).strip()
        if not summary:
            summary = "Incident processed; no text summary was available."
        return BriefingReport(
            summary=summary,
            priority_probability=priority_prediction.priority_probability,
            details=dict(features),
            priority_tier=priority_prediction.priority_tier,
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
            "extracted_text_info",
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

        priority_probability_percent = as_percentage(report.priority_probability)
        if priority_probability_percent is None:
            raise ValueError("Priority probability must be present in a report.")

        serialized_report: BriefingReportJSON = {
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
            "priority_probability_percent": priority_probability_percent,
            "priority_tier": report.priority_tier,
            "requires_human_dispatcher_review": (
                report.requires_human_dispatcher_review
            ),
            "additional_details": additional_details,
        }
        extracted_text_info = details.get("extracted_text_info")
        if extracted_text_info is not None:
            if not isinstance(extracted_text_info, Mapping):
                raise TypeError("Extracted text info must be a mapping or None.")
            for name in (
                "source",
                "incident_type",
                "setting",
                "location_mentions",
                "trapped",
                "injuries",
                "urgent_cues",
                "raw_text",
            ):
                if name in extracted_text_info:
                    serialized_report[name] = extracted_text_info[name]
        return serialized_report
