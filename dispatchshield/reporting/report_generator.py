"""Generates final incident briefing reports."""

from typing import Literal, Mapping

from dispatchshield.domain.results import BriefingReport, PriorityPrediction
from dispatchshield.reporting.report_schemas import (
    AudioReportJSON,
    BriefingReportJSON,
    TextReportJSON,
    VisionReportJSON,
)
from dispatchshield.utilities import as_percentage


class ReportGenerator:
    """Build briefing reports and serialize them into the public JSON shape."""

    # Build a report object from extracted features and the priority prediction.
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

    # Convert the report into its public, modality-grouped JSON representation.
    @classmethod
    def to_dict(cls, report: BriefingReport) -> BriefingReportJSON:
        """Organize report fields by modality and convert normalized values to percent."""
        details = report.details
        probabilities = details.get("distress_probabilities")
        if probabilities is not None and not isinstance(probabilities, Mapping):
            raise TypeError("Distress probabilities must be a mapping or None.")
        audio: AudioReportJSON = {}
        distress_level = details.get("distress_level")
        if distress_level is not None:
            audio["distress_level"] = distress_level
        distress_confidence = as_percentage(details.get("distress_confidence"))
        if distress_confidence is not None:
            audio["distress_confidence_percent"] = distress_confidence
        if isinstance(probabilities, Mapping):
            audio["distress_probabilities_percent"] = {
                str(label): as_percentage(probability)
                for label, probability in probabilities.items()
            }

        priority_probability_percent = as_percentage(report.priority_probability)
        if priority_probability_percent is None:
            raise ValueError("Priority probability must be present in a report.")

        vision: VisionReportJSON = {}
        severity = as_percentage(details.get("severity"))
        if severity is not None:
            vision["severity_percent"] = severity
        severity_label = details.get("severity_label")
        if severity_label is not None:
            vision["severity_label"] = severity_label
        vision_confidence = as_percentage(details.get("vision_confidence"))
        if vision_confidence is not None:
            vision["vision_confidence_percent"] = vision_confidence

        serialized_report: BriefingReportJSON = {
            "audio": audio,
            "vision": vision,
            "priority_probability_percent": priority_probability_percent,
            "priority_tier": report.priority_tier,
            "requires_human_dispatcher_review": (
                report.requires_human_dispatcher_review
            ),
        }
        extracted_text_info = details.get("extracted_text_info")
        if extracted_text_info is not None:
            if not isinstance(extracted_text_info, Mapping):
                raise TypeError("Extracted text info must be a mapping or None.")
            text_source = extracted_text_info.get("source")
            if text_source == "transcript":
                report_source: Literal["transcription", "direct_text"] = (
                    "transcription"
                )
            elif text_source == "direct_text":
                report_source = "direct_text"
            else:
                raise ValueError(f"Unsupported text source: {text_source!r}.")
            raw_text = extracted_text_info.get("raw_text")
            if not isinstance(raw_text, str):
                raise TypeError("Extracted raw text must be a string.")
            text_report: TextReportJSON = {
                "source": report_source,
                "raw_text": raw_text,
            }
            incident_types: dict[
                str,
                Literal[
                    "structural_fire", "wildfire", "smoke_gas", "other", "unknown"
                ],
            ] = {
                "structural_fire": "structural_fire",
                "wildfire": "wildfire",
                "smoke_gas": "smoke_gas",
                "other": "other",
                "unknown": "unknown",
            }
            incident_type = extracted_text_info.get("incident_type")
            if incident_type is not None:
                if not isinstance(incident_type, str) or incident_type not in incident_types:
                    raise ValueError(f"Unsupported incident type: {incident_type!r}.")
                text_report["incident_type"] = incident_types[incident_type]

            settings: dict[str, Literal["indoor", "outdoor", "unknown"]] = {
                "indoor": "indoor",
                "outdoor": "outdoor",
                "unknown": "unknown",
            }
            setting = extracted_text_info.get("setting")
            if setting is not None:
                if not isinstance(setting, str) or setting not in settings:
                    raise ValueError(f"Unsupported incident setting: {setting!r}.")
                text_report["setting"] = settings[setting]

            for name in ("location_mentions", "urgent_cues"):
                value = extracted_text_info.get(name)
                if value is not None:
                    if not isinstance(value, list) or not all(
                        isinstance(item, str) for item in value
                    ):
                        raise TypeError(f"Extracted {name} must be a list of strings.")
                    if name == "location_mentions":
                        text_report["location_mentions"] = value
                    else:
                        text_report["urgent_cues"] = value

            for name in ("trapped", "injuries"):
                value = extracted_text_info.get(name)
                if value is not None:
                    if value not in ("Yes", "No", "N/A"):
                        raise ValueError(f"Unsupported {name} status: {value!r}.")
                    if name == "trapped":
                        text_report["trapped"] = value
                    else:
                        text_report["injuries"] = value
            serialized_report["text"] = text_report
        else:
            transcript = details.get("transcript")
            direct_text = details.get("text")
            if isinstance(transcript, str):
                serialized_report["text"] = {
                    "source": "transcription",
                    "raw_text": transcript,
                }
            elif isinstance(direct_text, str):
                serialized_report["text"] = {
                    "source": "direct_text",
                    "raw_text": direct_text,
                }
        return serialized_report
