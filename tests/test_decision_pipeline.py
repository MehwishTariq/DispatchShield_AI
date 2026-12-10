import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from dispatchshield.domain.results import IncidentPayload, PriorityPrediction
from dispatchshield.application import _build_pipeline, main
from dispatchshield.engine.details_extractor import DetailsExtractor
from dispatchshield.engine.priority_assigner import PriorityAssigner
from dispatchshield.engine.shield_guardrail import ShieldGuardrail
from dispatchshield.models.base_audio_model import AudioInput, BaseAudioModel, ModelOutput
from dispatchshield.models.nlp.distilbert_nlp_model import DistilBERTNERModel
from dispatchshield.pipeline.pipeline_manager import PipelineManager
from dispatchshield.reporting.report_generator import ReportGenerator
from dispatchshield.models.audio.whisper_model.whisper_asr_model import WhisperASRModel
from dispatchshield.models.audio.whisper_model.whisper_engine import WhisperEngine


class DecisionPipelineTests(unittest.TestCase):
    def test_application_composes_nlp_model_for_text_input(self) -> None:
        with patch("dispatchshield.application.DistilBERTNERModel") as model_factory:
            pipeline = _build_pipeline(IncidentPayload(text="Smoke in a building"))

        model_factory.assert_called_once_with()
        self.assertEqual(pipeline._nlp_models, [model_factory.return_value])

    def test_whisper_engine_defaults_to_bundled_audio_assets(self) -> None:
        engine = WhisperEngine()

        self.assertTrue(engine._classifier_checkpoint.is_file())

    def test_whisper_engine_recognizes_saved_processor_config_formats(self) -> None:
        for processor_config in ("preprocessor_config.json", "processor_config.json"):
            with self.subTest(processor_config=processor_config):
                with TemporaryDirectory() as directory:
                    model_dir = Path(directory) / "whisper_small_multitask"
                    model_dir.mkdir()
                    for filename in (
                        "config.json",
                        "model.safetensors",
                        processor_config,
                        "tokenizer.json",
                        "distress_classifier.pt",
                    ):
                        (model_dir / filename).touch()

                    self.assertTrue(
                        WhisperEngine(models_dir=Path(directory))._has_saved_model()
                    )

    def test_whisper_asr_uses_explicit_task_and_disables_bpe_cleanup(self) -> None:
        model = Mock()
        model.generate.return_value = ["generated tokens"]
        processor = Mock()
        processor.batch_decode.return_value = [" Smoke in the kitchen. "]
        engine = Mock()
        engine.get_transcription_model.return_value = (model, processor, "cpu")

        with patch(
            "dispatchshield.models.audio.whisper_model.whisper_asr_model.prepare_whisper_features",
            return_value="features",
        ):
            result = WhisperASRModel(engine).process(Path("incident.wav"))

        model.generate.assert_called_once_with(
            "features",
            num_beams=1,
            task="transcribe",
        )
        processor.batch_decode.assert_called_once_with(
            ["generated tokens"],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        self.assertEqual(result["transcript"], "Smoke in the kitchen.")

    def test_application_generates_report_for_text_only_incident(self) -> None:
        payload = IncidentPayload(text="Smoke in the kitchen")
        zero_shot = Mock(
            classify=Mock(
                side_effect=lambda text, candidate_labels: (
                    candidate_labels[0],
                    0.9,
                )
            )
        )
        text_model = DistilBERTNERModel(
            device="cpu",
            classifier=zero_shot,
            ner_pipeline=Mock(return_value=[]),
        )
        report = PipelineManager(nlp_models=[text_model]).process(payload)

        self.assertEqual(report.summary, "Smoke in the kitchen")
        self.assertEqual(report.priority_tier, "P4")
        self.assertTrue(report.requires_human_dispatcher_review)

    def test_pipeline_skips_nlp_models_for_blank_text(self) -> None:
        pipeline_factory = Mock()
        text_model = DistilBERTNERModel(
            device="cpu",
            pipeline_factory=pipeline_factory,
        )
        nlp_model = Mock()
        pipeline = PipelineManager(
            nlp_models=[nlp_model, text_model],
        )

        pipeline.process(IncidentPayload(text=" "))

        pipeline_factory.assert_not_called()
        nlp_model.process.assert_not_called()

    def test_pipeline_releases_audio_resources_before_nlp_inference(self) -> None:
        events = []
        audio_model = Mock(spec=BaseAudioModel)
        audio_model.process.side_effect = lambda _audio: (
            events.append("audio") or {"transcript": "Fire reported"}
        )
        audio_model.release.side_effect = lambda: events.append("release")
        nlp_model = Mock()
        nlp_model.process.side_effect = lambda _text: (
            events.append("nlp") or {"extracted_text_info": {}}
        )
        priority_assigner = Mock()
        priority_assigner.assign.return_value = PriorityPrediction(
            priority_probability=0.8,
            priority_tier="P2",
        )
        pipeline = PipelineManager(
            audio_models=[audio_model],
            nlp_models=[nlp_model],
            priority_assigner=priority_assigner,
            report_generator=Mock(),
        )

        pipeline.process(IncidentPayload(audio=Path("incident.wav")))

        self.assertEqual(events, ["audio", "release", "nlp"])

    def test_pipeline_can_keep_audio_models_loaded_for_repeated_runs(self) -> None:
        audio_model = Mock(spec=BaseAudioModel)
        audio_model.process.return_value = {"transcript": "Fire reported"}
        nlp_model = Mock()
        nlp_model.process.return_value = {"extracted_text_info": {}}
        priority_assigner = Mock()
        priority_assigner.assign.return_value = PriorityPrediction(
            priority_probability=0.8,
            priority_tier="P2",
        )
        pipeline = PipelineManager(
            audio_models=[audio_model],
            nlp_models=[nlp_model],
            priority_assigner=priority_assigner,
            report_generator=Mock(),
            release_audio_models_after_processing=False,
        )

        pipeline.process(IncidentPayload(audio=Path("incident.wav")))

        audio_model.release.assert_not_called()
        nlp_model.process.assert_called_once()

    def test_pipeline_records_component_timings_when_requested(self) -> None:
        nlp_model = Mock()
        nlp_model.process.return_value = {"extracted_text_info": {}}
        strategy = Mock()
        strategy.predict.return_value = PriorityPrediction(
            priority_probability=0.8,
            priority_tier="P2",
        )
        priority_assigner = PriorityAssigner(
            strategy=strategy,
            guardrail=Mock(),
        )
        pipeline = PipelineManager(
            nlp_models=[nlp_model],
            priority_assigner=priority_assigner,
            report_generator=Mock(),
        )
        timings = {}

        pipeline.process(
            IncidentPayload(text="Fire reported"),
            timings=timings,
        )

        self.assertTrue(
            {
                "nlp_extraction_seconds",
                "feature_aggregation_seconds",
                "priority_fusion_seconds",
                "guardrail_seconds",
                "report_generation_seconds",
            }.issubset(timings)
        )
        self.assertTrue(all(duration >= 0 for duration in timings.values()))

    def test_running_without_arguments_prompts_for_inputs(self) -> None:
        output = io.StringIO()
        errors = io.StringIO()
        report = ReportGenerator().generate(
            {},
            PriorityPrediction(priority_probability=0.65, priority_tier="P4"),
        )
        with (
            patch(
                "builtins.input",
                side_effect=["", '"testdata\\fireTest3.jpeg"', ""],
            ),
            patch(
                "dispatchshield.application._build_pipeline",
            ) as build_pipeline,
            redirect_stdout(output),
            redirect_stderr(errors),
        ):
            build_pipeline.return_value.process.return_value = report
            result = main([])

        self.assertEqual(result, 0)
        build_pipeline.assert_called_once_with(
            IncidentPayload(image=Path("testdata\\fireTest3.jpeg"))
        )
        build_pipeline.return_value.process.assert_called_once_with(
            IncidentPayload(image=Path("testdata\\fireTest3.jpeg"))
        )
        self.assertIn("Enter an audio file path", output.getvalue())
        self.assertIn("Examples: testdata\\audioTest1.mp3", output.getvalue())
        self.assertIn("Provide at least one input", output.getvalue())
        self.assertIn('"priority_tier": "P4"', output.getvalue())

    def test_application_reports_processing_duration_separately_from_json(self) -> None:
        output = io.StringIO()
        errors = io.StringIO()
        event_order = []
        timer_values = iter((5.0, 6.25))
        report = ReportGenerator().generate(
            {},
            PriorityPrediction(priority_probability=0.65, priority_tier="P4"),
        )

        def build_pipeline(_payload):
            event_order.append("models-loaded")
            return pipeline

        def read_timer():
            event_order.append(
                "timer-started"
                if "timer-started" not in event_order
                else "timer-stopped"
            )
            return next(timer_values)

        pipeline = Mock()
        pipeline.process.side_effect = lambda payload: (
            event_order.append("inference") or report
        )

        with (
            patch(
                "dispatchshield.application._build_pipeline",
                side_effect=build_pipeline,
            ) as build_pipeline_mock,
            patch(
                "dispatchshield.application.time.perf_counter",
                side_effect=read_timer,
            ),
            redirect_stdout(output),
            redirect_stderr(errors),
        ):
            result = main(["--text", "Smoke in the kitchen"])

        self.assertEqual(result, 0)
        build_pipeline_mock.assert_called_once_with(
            IncidentPayload(text="Smoke in the kitchen")
        )
        pipeline.process.assert_called_once_with(
            IncidentPayload(text="Smoke in the kitchen")
        )
        self.assertEqual(
            event_order,
            ["models-loaded", "timer-started", "inference", "timer-stopped"],
        )
        self.assertIn('"priority_tier": "P4"', output.getvalue())
        self.assertNotIn("Processing completed", output.getvalue())
        self.assertIn("Processing completed in 1.25 seconds.", errors.getvalue())

    def test_report_json_groups_modality_and_exposes_priority_fields(self) -> None:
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
            PriorityPrediction(priority_probability=0.92, priority_tier="P1"),
        )

        report_dict = ReportGenerator.to_dict(report)
        self.assertEqual(report_dict["audio"].get("distress_level"), "High")
        self.assertNotIn("transcript", report_dict["audio"])
        self.assertEqual(
            report_dict["audio"].get("distress_confidence_percent"), 80.0
        )
        self.assertEqual(
            report_dict["audio"].get("distress_probabilities_percent"),
            {"High": 80.0},
        )
        self.assertEqual(report_dict["vision"].get("severity_percent"), 100.0)
        self.assertEqual(report_dict["vision"].get("vision_confidence_percent"), 70.0)
        self.assertEqual(
            report_dict["priority_probability_percent"], 92.0
        )
        self.assertNotIn("combined", report_dict)
        self.assertEqual(report_dict["priority_tier"], "P1")
        self.assertFalse(report_dict["requires_human_dispatcher_review"])
        self.assertNotIn("summary", report_dict)
        self.assertNotIn("additional_details", report_dict)
        self.assertEqual(
            report_dict.get("text"),
            {
                "source": "transcription",
                "raw_text": "Smoke detected",
            },
        )

    def test_report_uses_fallback_summary_when_text_is_missing(self) -> None:
        report = ReportGenerator().generate(
            {"transcript": None, "text": None},
            PriorityPrediction(priority_probability=0.65, priority_tier="P4"),
        )

        self.assertEqual(
            report.summary,
            "Incident processed; no text summary was available.",
        )

    def test_report_omits_unproduced_modality_fields(self) -> None:
        report = ReportGenerator().generate(
            {},
            PriorityPrediction(priority_probability=0.65, priority_tier="P4"),
        )

        report_dict = ReportGenerator.to_dict(report)

        self.assertEqual(report_dict["audio"], {})
        self.assertEqual(report_dict["vision"], {})
        self.assertNotIn("text", report_dict)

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

    def test_any_audio_vision_severity_mismatch_requires_review(self) -> None:
        for distress_level, severity_label in (
            ("Low", "Medium"),
            ("Medium", "High"),
            ("Low", "High"),
        ):
            with self.subTest(
                distress_level=distress_level,
                severity_label=severity_label,
            ):
                features: dict[str, object] = {
                    "distress_level": distress_level,
                    "severity_label": severity_label,
                }

                ShieldGuardrail().verify(features, 0.9)

                self.assertTrue(features["requires_human_dispatcher_review"])

    def test_review_uses_modality_agreement_instead_of_confidence(self) -> None:
        features = {
            "distress_level": 2,
            "severity_label": " High ",
            "confidence": 0.1,
        }

        ShieldGuardrail().verify(features, 0.9)

        self.assertFalse(features["requires_human_dispatcher_review"])

    def test_missing_modality_requires_human_review(self) -> None:
        for features in (
            {"distress_level": "High", "confidence": 0.99},
            {"severity_label": "Low", "confidence": 0.99},
            {},
        ):
            with self.subTest(features=features):
                ShieldGuardrail().verify(features, 0.9)

                self.assertTrue(features["requires_human_dispatcher_review"])

    def test_numeric_vision_severity_is_compared_to_audio_level(self) -> None:
        features: dict[str, object] = {
            "distress_level": "Medium",
            "severity": 1.0,
        }

        ShieldGuardrail().verify(features, 0.9)

        self.assertTrue(features["requires_human_dispatcher_review"])

    def test_report_uses_predicted_tier_and_probability(self) -> None:
        report = ReportGenerator().generate(
            {},
            PriorityPrediction(priority_probability=0.25, priority_tier="P1"),
        )

        self.assertEqual(report.priority_probability, 0.25)
        self.assertEqual(report.priority_tier, "P1")
        report_dict = ReportGenerator.to_dict(report)
        self.assertEqual(report_dict["priority_probability_percent"], 25.0)

    def test_pipeline_returns_tier_and_handles_audio_only_input(self) -> None:
        class AudioModel(BaseAudioModel):
            def process(self, audio: AudioInput) -> ModelOutput:
                return {
                    "audio_source": audio,
                    "transcript": "Smoke in the kitchen",
                    "distress_level": "High",
                    "distress_confidence": 0.9,
                }

        zero_shot = Mock(
            classify=Mock(
                side_effect=lambda text, candidate_labels: (
                    candidate_labels[0],
                    0.9,
                )
            )
        )
        text_model = DistilBERTNERModel(
            device="cpu",
            classifier=zero_shot,
            ner_pipeline=Mock(return_value=[]),
        )
        report = PipelineManager(
            audio_models=[AudioModel()],
            nlp_models=[text_model],
        ).process(IncidentPayload(audio="incident.wav"))

        self.assertEqual(report.priority_tier, "P1")
        self.assertGreaterEqual(report.priority_probability, 0.0)
        self.assertLessEqual(report.priority_probability, 1.0)
        self.assertTrue(report.requires_human_dispatcher_review)
        self.assertIsNone(report.details["severity"])


if __name__ == "__main__":
    unittest.main()
