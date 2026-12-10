"""Application entry point for producing incident briefing reports."""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dispatchshield.domain.results import IncidentPayload
from dispatchshield.models.nlp.distilbert_nlp_model import DistilBERTNERModel
from dispatchshield.pipeline.pipeline_manager import PipelineManager
from dispatchshield.reporting.report_generator import ReportGenerator


# Assemble only the modality models needed for this incident.
def _build_pipeline(payload: IncidentPayload) -> PipelineManager:
    """Load the required models and build their incident-processing pipeline."""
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

    nlp_models = []
    if payload.audio is not None or payload.text is not None:
        nlp_models.append(DistilBERTNERModel())

    return PipelineManager(
        audio_models=audio_models,
        vision_models=vision_models,
        nlp_models=nlp_models,
    )

# Remove optional quotes from paths pasted from Windows Explorer.
def _prompt_for_path(prompt: str) -> Optional[Path]:
    path_text = input(prompt).strip()
    if (
        len(path_text) >= 2
        and path_text[0] == path_text[-1]
        and path_text[0] in ("'", '"')
    ):
        path_text = path_text[1:-1].strip()
    return Path(path_text) if path_text else None


# Parse inputs, run the incident pipeline, and print its report and duration.
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate a prioritized DispatchShield incident briefing."
    )
    parser.add_argument("--audio", type=Path, help="Path to incident audio")
    parser.add_argument("--image", type=Path, help="Path to incident image")
    parser.add_argument("--text", help="Incident text when no transcript is available")
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Prompt for any inputs not provided as options",
    )
    args = parser.parse_args(argv)

    if args.interactive or (
        args.audio is None and args.image is None and args.text is None
    ):
        print(
            "Enter an audio file path, an image file path, incident text, "
            "or any combination."
        )
        print(
            "File paths can be relative to the current directory "
            "or absolute paths."
        )
        print(r"Examples: testdata\audioTest1.mp3 and testdata\fireTest3.jpeg")
        print(
            "Each input is optional; leave it blank to skip. "
            "Provide at least one input."
        )
        if args.audio is None:
            args.audio = _prompt_for_path(
                "Path to the incident audio file [Enter to skip]: "
            )
        if args.image is None:
            args.image = _prompt_for_path(
                "Path to the incident image file [Enter to skip]: "
            )
        if args.text is None:
            text = input(
                "Incident description or caller text [Enter to skip]: "
            ).strip()
            args.text = text or None

    if args.audio is None and args.image is None and args.text is None:
        parser.error(
            "Provide at least one of --audio, --image, or --text, "
            "or enter an input when prompted."
        )
    for argument_name in ("audio", "image"):
        source = getattr(args, argument_name)
        if source is not None and not source.is_file():
            parser.error(f"--{argument_name} file does not exist: {source}")

    payload = IncidentPayload(audio=args.audio, image=args.image, text=args.text)
    pipeline = _build_pipeline(payload)
    processing_started = time.perf_counter()
    report = pipeline.process(payload)
    report_json = json.dumps(ReportGenerator.to_dict(report), indent=2, default=str)
    elapsed_seconds = time.perf_counter() - processing_started
    print(report_json)
    print(
        f"Processing completed in {elapsed_seconds:.2f} seconds.",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
