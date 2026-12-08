"""Application entry point for producing incident briefing reports."""

import argparse
import json
import math
from pathlib import Path
from typing import Mapping, Optional, Sequence, TypedDict

from dispatchshield.domain.results import BriefingReport, IncidentPayload
from dispatchshield.models.base_nlp_model import BaseNLPModel
from dispatchshield.pipeline.pipeline_manager import PipelineManager


class AudioReportJSON(TypedDict):
    transcript: object
    distress_level: object
    distress_confidence_percent: Optional[float]
    distress_probabilities_percent: Optional[dict[str, Optional[float]]]


class VisionReportJSON(TypedDict):
    severity_percent: Optional[float]
    severity_label: object
    vision_confidence_percent: Optional[float]


class CombinedReportJSON(TypedDict):
    confidence_percent: Optional[float]
    priority_score_percent: float
    priority_tier: str
    requires_human_dispatcher_review: bool


class BriefingReportJSON(TypedDict):
    summary: str
    audio: AudioReportJSON
    vision: VisionReportJSON
    combined: CombinedReportJSON
    additional_details: dict[str, object]


def generate_briefing(
    payload: IncidentPayload,
    nlp_models: Sequence[BaseNLPModel] = (),
) -> BriefingReport:
    """Load models for provided modalities and return the resulting report."""
    audio_models = []
    if payload.audio is not None:
        from dispatchshield.models.audio.whisper_model.whisper_asr_model import (
            WhisperASRModel,
        )
        from dispatchshield.models.audio.whisper_model.whisper_distress_model import (
            WhisperDistressModel,
        )
        from dispatchshield.models.audio.whisper_model.whisper_engine import (
            WhisperEngine,
        )

        audio_engine = WhisperEngine()
        audio_models = [
            WhisperASRModel(audio_engine),
            WhisperDistressModel(audio_engine),
        ]

    vision_models = []
    if payload.image is not None:
        from dispatchshield.models.vision.resnet50_model.resnet50_severity_model import (
            ResNet50SeverityModel,
        )

        vision_models = [ResNet50SeverityModel()]

    pipeline = PipelineManager(
        audio_models=audio_models,
        vision_models=vision_models,
        nlp_models=nlp_models,
    )
    return pipeline.process(payload)


def _as_percentage(value: object) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("Percentage values must be numeric or None.")
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Percentage values must be finite and between 0 and 1.")
    return round(float(value) * 100, 2)


def report_to_dict(report: BriefingReport) -> BriefingReportJSON:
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
            str(label): _as_percentage(probability)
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
            "distress_confidence_percent": _as_percentage(
                details.get("distress_confidence")
            ),
            "distress_probabilities_percent": probabilities_percent,
        },
        "vision": {
            "severity_percent": _as_percentage(details.get("severity")),
            "severity_label": details.get("severity_label"),
            "vision_confidence_percent": _as_percentage(
                details.get("vision_confidence")
            ),
        },
        "combined": {
            "confidence_percent": _as_percentage(details.get("confidence")),
            "priority_score_percent": round(report.priority_score * 100, 2),
            "priority_tier": report.priority_tier,
            "requires_human_dispatcher_review": (
                report.requires_human_dispatcher_review
            ),
        },
        "additional_details": additional_details,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate a prioritized DispatchShield incident briefing."
    )
    parser.add_argument("--audio", type=Path, help="Path to incident audio")
    parser.add_argument("--image", type=Path, help="Path to incident image")
    parser.add_argument("--text", help="Incident text when no transcript is available")
    args = parser.parse_args(argv)

    if args.audio is None and args.image is None and args.text is None:
        parser.error("Provide at least one of --audio, --image, or --text.")
    for argument_name in ("audio", "image"):
        source = getattr(args, argument_name)
        if source is not None and not source.is_file():
            parser.error(f"--{argument_name} file does not exist: {source}")

    report = generate_briefing(
        IncidentPayload(audio=args.audio, image=args.image, text=args.text)
    )
    print(json.dumps(report_to_dict(report), indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
