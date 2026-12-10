"""Benchmark warm pipeline latency by stage and end-to-end."""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dispatchshield.application import _build_pipeline
from dispatchshield.domain.results import IncidentPayload
from dispatchshield.reporting.report_generator import ReportGenerator


_TARGETS_SECONDS = {
    "audio_inference_seconds": 1.5,
    "vision_inference_seconds": 0.8,
    "nlp_extraction_seconds": 0.5,
    "priority_fusion_seconds": 0.01,
    "guardrail_and_report_seconds": 0.05,
    "end_to_end_seconds": 3.0,
}


# Parse inputs, warm the lazy models, and report repeated latency measurements.
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark warm DispatchShield pipeline latency."
    )
    parser.add_argument("--audio", type=Path, help="Path to incident audio")
    parser.add_argument("--image", type=Path, help="Path to incident image")
    parser.add_argument("--text", help="Incident text or transcript")
    parser.add_argument("--runs", type=int, default=10, help="Measured runs")
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="Unmeasured model-warmup runs (at least one)",
    )
    args = parser.parse_args(argv)

    if args.audio is None and args.image is None and args.text is None:
        parser.error("Provide at least one of --audio, --image, or --text.")
    if args.runs < 1:
        parser.error("--runs must be at least 1.")
    if args.warmup < 1:
        parser.error("--warmup must be at least 1 to exclude model loading.")
    for argument_name in ("audio", "image"):
        source = getattr(args, argument_name)
        if source is not None and not source.is_file():
            parser.error(f"--{argument_name} file does not exist: {source}")

    payload = IncidentPayload(audio=args.audio, image=args.image, text=args.text)
    model_setup_started = time.perf_counter()
    pipeline = _build_pipeline(
        payload,
        release_audio_models_after_processing=False,
    )
    model_setup_seconds = time.perf_counter() - model_setup_started

    warmup_started = time.perf_counter()
    for _ in range(args.warmup):
        report = pipeline.process(payload)
        json.dumps(ReportGenerator.to_dict(report), indent=2, default=str)
    warmup_seconds = time.perf_counter() - warmup_started

    samples: dict[str, list[float]] = {}
    for _ in range(args.runs):
        timings: dict[str, float] = {}
        run_started = time.perf_counter()
        report = pipeline.process(payload, timings=timings)

        serialization_started = time.perf_counter()
        serialized = ReportGenerator.to_dict(report)
        json.dumps(serialized, indent=2, default=str)
        timings["report_serialization_seconds"] = (
            time.perf_counter() - serialization_started
        )
        timings["guardrail_and_report_seconds"] = sum(
            timings.get(name, 0.0)
            for name in (
                "guardrail_seconds",
                "report_generation_seconds",
                "report_serialization_seconds",
            )
        )
        timings["end_to_end_seconds"] = time.perf_counter() - run_started

        for name, duration in timings.items():
            samples.setdefault(name, []).append(duration)

    metrics = {}
    for name, target in _TARGETS_SECONDS.items():
        durations = samples.get(name)
        if not durations:
            metrics[name] = {"status": "not_measured"}
            continue
        median = statistics.median(durations)
        metrics[name] = {
            "median_ms": round(median * 1000, 3),
            "min_ms": round(min(durations) * 1000, 3),
            "max_ms": round(max(durations) * 1000, 3),
            "target_ms": round(target * 1000, 3),
            "target_met": median < target,
        }

    print(
        json.dumps(
            {
                "warmup_runs": args.warmup,
                "measured_runs": args.runs,
                "model_setup_seconds_excluding_lazy_loads": round(
                    model_setup_seconds,
                    3,
                ),
                "warmup_seconds_including_model_load": round(warmup_seconds, 3),
                "latency_metrics": metrics,
                "component_samples_ms": {
                    name: [round(value * 1000, 3) for value in values]
                    for name, values in samples.items()
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
