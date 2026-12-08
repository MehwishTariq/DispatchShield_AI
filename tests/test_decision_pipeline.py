import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from dispatchshield.domain.results import IncidentPayload
from dispatchshield.application import generate_briefing, main
from dispatchshield.engine.details_extractor import DetailsExtractor
from dispatchshield.engine.priority_assigner import PriorityAssigner
from dispatchshield.engine.strategies.emergency_math_model import EmergencyMathModel
from dispatchshield.models.base_audio_model import AudioInput, BaseAudioModel, ModelOutput
from dispatchshield.pipeline.pipeline_manager import PipelineManager
from dispatchshield.reporting.report_generator import ReportGenerator
from dispatchshield.models.audio.whisper_model.whisper_engine import WhisperEngine


class DecisionPipelineTests(unittest.TestCase):
    def test_whisper_engine_defaults_to_bundled_audio_assets(self) -> None:
        engine = WhisperEngine()

        self.assertTrue(engine._classifier_checkpoint.is_file())

    def test_application_generates_report_for_text_only_incident(self) -> None:
        report = generate_briefing(IncidentPayload(text="Smoke in the kitchen"))

        self.assertEqual(report.summary, "Smoke in the kitchen")
        self.assertEqual(report.priority_tier, "P4")
        self.assertTrue(report.requires_human_dispatcher_review)

    def test_running_without_arguments_prompts_for_inputs(self) -> None:
        output = io.StringIO()
        report = ReportGenerator().generate({}, 0.25)
        with (
            patch(
                "builtins.input",
                side_effect=["", "testdata\\fireTest3.jpeg", ""],
            ),
            patch(
                "dispatchshield.application.generate_briefing",
                return_value=report,
            ) as generate,
            redirect_stdout(output),
        ):
            result = main([])

        self.assertEqual(result, 0)
        generate.assert_called_once_with(
            IncidentPayload(image=Path("testdata\\fireTest3.jpeg"))
        )
        self.assertIn("Enter an audio file path", output.getvalue())
        self.assertIn("Examples: testdata\\audioTest1.mp3", output.getvalue())
        self.assertIn("Provide at least one input", output.getvalue())
        self.assertIn('"priority_tier": "P4"', output.getvalue())

    def test_report_json_groups_modality_and_combined_values(self) -> None:
        report = ReportGenerator().generate(
            {
                "transcript": "Smoke detected",
                "distress_level": "High",
                "distress_confidence": 0.8,
                "distress_probabilities": {"High": 0.8},
                "severity": 1.0,
                "severity_label": "High",
                "vision_confidence": 0.7,
                "confidence": 0.75,
                "requires_human_dispatcher_review": False,
                "entities": ["smoke"],
            },
            1.0,
        )

        report_dict = ReportGenerator.to_dict(report)
        self.assertEqual(report_dict["audio"]["distress_level"], "High")
        self.assertEqual(report_dict["audio"]["distress_confidence_percent"], 80.0)
        self.assertEqual(
            report_dict["audio"]["distress_probabilities_percent"], {"High": 80.0}
        )
        self.assertEqual(report_dict["vision"]["severity_percent"], 100.0)
        self.assertEqual(report_dict["vision"]["vision_confidence_percent"], 70.0)
        self.assertEqual(report_dict["combined"]["confidence_percent"], 75.0)
        self.assertEqual(report_dict["combined"]["priority_score_percent"], 100.0)
        self.assertEqual(report_dict["combined"]["priority_tier"], "P1")
        self.assertEqual(report_dict["additional_details"], {"entities": ["smoke"]})

    def test_report_uses_fallback_summary_when_text_is_missing(self) -> None:
        report = ReportGenerator().generate(
            {"transcript": None, "text": None},
            0.25,
        )

        self.assertEqual(
            report.summary,
            "Incident processed; no text summary was available.",
        )

    def test_extractor_sets_missing_modality_features_to_none(self) -> None:
        raw_features = DetailsExtractor().extract(
            IncidentPayload(image="incident.jpg"),
            [{"severity": 0.72, "severity_label": "Medium", "confidence": 0.8}],
        )

        features = raw_features.as_dict()
        self.assertIsNone(features["distress_level"])
        self.assertIsNone(features["transcript"])
        self.assertEqual(features["severity"], 0.72)
        self.assertNotIn("S_vis", features)
        self.assertEqual(features["confidence"], 0.8)

    def test_priority_tiers_and_precedence(self) -> None:
        model = EmergencyMathModel()
        self.assertEqual(
            model.priority_tier({"distress_level": "High", "severity": 0.6}), "P1"
        )
        self.assertEqual(model.priority_tier({"severity": 0.8}), "P1")
        self.assertEqual(
            model.priority_tier({"distress_level": "Medium", "severity": 0.5}), "P2"
        )
        self.assertEqual(
            model.priority_tier({"distress_level": "Medium", "severity": 0.4}), "P3"
        )
        self.assertEqual(
            model.priority_tier({"distress_level": "Low", "severity": 0.4}), "P4"
        )

    def test_low_confidence_is_reported_for_human_review(self) -> None:
        features = {"distress_level": "High", "severity": None, "confidence": 0.64}
        score = PriorityAssigner().assign(features)

        self.assertEqual(score, 1.0)
        self.assertTrue(features["requires_human_dispatcher_review"])

    def test_confidence_at_threshold_does_not_require_review(self) -> None:
        features = {"distress_level": "Low", "severity": 0.2, "confidence": 0.65}
        PriorityAssigner().assign(features)

        self.assertFalse(features["requires_human_dispatcher_review"])

    def test_pipeline_returns_tier_and_handles_audio_only_input(self) -> None:
        class AudioModel(BaseAudioModel):
            def process(self, audio: AudioInput) -> ModelOutput:
                return {
                    "audio_source": audio,
                    "transcript": "Smoke in the kitchen",
                    "distress_level": "High",
                    "distress_confidence": 0.9,
                }

        report = PipelineManager(audio_models=[AudioModel()]).process(
            IncidentPayload(audio="incident.wav")
        )

        self.assertEqual(report.priority_tier, "P1")
        self.assertEqual(report.priority_score, 1.0)
        self.assertFalse(report.requires_human_dispatcher_review)
        self.assertIsNone(report.details["severity"])


if __name__ == "__main__":
    unittest.main()
