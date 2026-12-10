import unittest
from unittest.mock import Mock, patch

import numpy as np

from dispatchshield.domain.results import IncidentPayload
from dispatchshield.engine.priority_assigner import PriorityAssigner
from dispatchshield.engine.shield_guardrail import ShieldGuardrail
from dispatchshield.engine.strategies.xgboost_priority_model import (
    FEATURE_COLUMNS,
    XGBoostPriorityModel,
)
from dispatchshield.models.nlp.distilbert_nlp_model import (
    DistilBERTNERModel,
)
from dispatchshield.pipeline.pipeline_manager import PipelineManager
from dispatchshield.reporting.report_generator import ReportGenerator


class FakeZeroShotClassifier:
    def __init__(self):
        self.candidate_calls = []

    def __call__(self, text, candidate_labels, hypothesis_template):
        self.candidate_calls.append(candidate_labels)
        if hypothesis_template != "This incident involves {}.":
            raise AssertionError("Unexpected zero-shot hypothesis template.")
        lowered = text.casefold()
        selected = candidate_labels[-1]
        if "structural fire or building fire" in candidate_labels:
            if "brush" in lowered or "wildfire" in lowered:
                selected = "wildfire or outdoor brush fire"
            elif "fire" in lowered:
                selected = "structural fire or building fire"
        elif "indoor or inside a building" in candidate_labels:
            if "outside" in lowered or "outdoor" in lowered or "brush" in lowered:
                selected = "outdoor or outside"
            elif "inside" in lowered or "indoor" in lowered or "building" in lowered:
                selected = "indoor or inside a building"
        elif "people are trapped or cannot exit" in candidate_labels:
            if "not trapped" in lowered or "no one is trapped" in lowered:
                selected = "no one is trapped and everyone can exit"
            elif "trapped" in lowered or "cannot get out" in lowered:
                selected = "people are trapped or cannot exit"
        elif "someone is injured or burned" in candidate_labels:
            if "not injured" in lowered or "no one is injured" in lowered:
                selected = "no one is injured or burned"
            elif "injured" in lowered or "burned" in lowered:
                selected = "someone is injured or burned"
        elif "no fire trucks or response units are on scene" in candidate_labels:
            if "no fire truck" in lowered:
                selected = "no fire trucks or response units are on scene"
        elif "the fire is spreading rapidly" in candidate_labels:
            if "spreading rapidly" in lowered:
                selected = "the fire is spreading rapidly"

        scores = [0.9 if label == selected else 0.1 for label in candidate_labels]
        ordered = sorted(zip(candidate_labels, scores), key=lambda item: item[1], reverse=True)
        return {
            "labels": [label for label, _ in ordered],
            "scores": [score for _, score in ordered],
        }

    def classify(self, text, candidate_labels):
        response = self(
            text,
            candidate_labels,
            hypothesis_template="This incident involves {}.",
        )
        return response["labels"][0], response["scores"][0]


class IncidentTextExtractionTests(unittest.TestCase):
    def make_extractor(self, entities=None):
        return DistilBERTNERModel(
            device="cpu",
            classifier=FakeZeroShotClassifier(),
            ner_pipeline=Mock(return_value=entities or []),
        )

    def test_fire_text_extracts_location_and_no_response_cue(self):
        extractor = self.make_extractor(
            [
                {"entity_group": "LOC", "word": "Springfield."},
                {"entity_group": "MISC", "word": "Main Street,"},
                {"entity_group": "ORG", "word": "Fire Department"},
                {"entity_group": "LOC", "word": "springfield"},
            ]
        )

        info = extractor.extract_incident_info(
            "Structural fire at Main Street, Springfield. No fire truck on scene.",
            "transcript",
        )

        self.assertEqual(info.incident_type, "structural_fire")
        self.assertEqual(info.location_mentions, ["Springfield", "Main Street"])
        self.assertEqual(
            info.urgent_cues,
            ["no fire trucks or response units on scene"],
        )
        self.assertEqual(info.source, "transcript")
        self.assertEqual(
            info.raw_text,
            "Structural fire at Main Street, Springfield. No fire truck on scene.",
        )

    def test_direct_text_detects_trapped_and_injured_people(self):
        info = self.make_extractor().extract_incident_info(
            "People are trapped inside and one person is injured.",
            "direct_text",
        )

        self.assertEqual(info.trapped, "Yes")
        self.assertEqual(info.injuries, "Yes")
        self.assertEqual(info.source, "direct_text")

    def test_explicit_positive_and_negative_conditions_are_distinguished(self):
        positive = self.make_extractor().extract_incident_info(
            "People are trapped inside and one person is injured.",
            "direct_text",
        )
        negative = self.make_extractor().extract_incident_info(
            "No one is trapped and no one is injured.",
            "direct_text",
        )

        self.assertEqual(positive.trapped, "Yes")
        self.assertEqual(positive.injuries, "Yes")
        self.assertEqual(negative.trapped, "No")
        self.assertEqual(negative.injuries, "No")

    def test_unmentioned_conditions_are_not_classified(self):
        classifier = FakeZeroShotClassifier()
        extractor = DistilBERTNERModel(
            device="cpu",
            classifier=classifier,
            ner_pipeline=Mock(return_value=[]),
        )

        info = extractor.extract_incident_info(
            "Smoke is coming from the building.",
            "direct_text",
        )

        self.assertEqual(info.trapped, "N/A")
        self.assertEqual(info.injuries, "N/A")
        self.assertFalse(
            any(
                "people are trapped or cannot exit" in candidates
                or "someone is injured or burned" in candidates
                for candidates in classifier.candidate_calls
            )
        )

    def test_outdoor_brush_fire_is_classified_as_wildfire(self):
        info = self.make_extractor().extract_incident_info(
            "An outdoor brush fire is spreading rapidly.",
            "direct_text",
        )

        self.assertEqual(info.incident_type, "wildfire")
        self.assertEqual(info.setting, "outdoor")
        self.assertIn("fire spreading rapidly", info.urgent_cues)

    def test_empty_text_returns_defaults_without_loading_pipelines(self):
        factory = Mock()
        extractor = DistilBERTNERModel(device="cpu", pipeline_factory=factory)

        info = extractor.extract_incident_info("", "direct_text")

        self.assertEqual(
            info.as_dict(),
            {
                "raw_text": "",
                "source": "direct_text",
                "incident_type": "unknown",
                "setting": "unknown",
                "location_mentions": [],
                "trapped": "N/A",
                "injuries": "N/A",
                "urgent_cues": [],
            },
        )
        factory.assert_not_called()

    def test_low_confidence_uses_safe_classification_fallbacks(self):
        classifier = Mock(
            classify=Mock(
                return_value=("structural fire or building fire", 0.54)
            )
        )
        extractor = DistilBERTNERModel(
            device="cpu",
            classifier=classifier,
            ner_pipeline=Mock(return_value=[]),
        )

        info = extractor.extract_incident_info(
            "Unclear emergency report.",
            "direct_text",
        )

        self.assertEqual(info.incident_type, "unknown")
        self.assertEqual(info.setting, "unknown")
        self.assertEqual(info.trapped, "N/A")
        self.assertEqual(info.injuries, "N/A")
        self.assertEqual(info.urgent_cues, [])

    def test_direct_text_only_reports_extraction_and_keeps_model_inputs_missing(self):
        with patch(
            "dispatchshield.engine.strategies.xgboost_priority_model.XGBClassifier"
        ) as classifier_factory:
            classifier = classifier_factory.return_value
            classifier.predict_proba.return_value = np.array([[0.1, 0.1, 0.1, 0.7]])
            priority_model = XGBoostPriorityModel()
            pipeline = PipelineManager(
                priority_assigner=PriorityAssigner(
                    strategy=priority_model,
                    guardrail=ShieldGuardrail(),
                ),
                nlp_models=[self.make_extractor()],
            )

            report = pipeline.process(
                IncidentPayload(text="Smoke inside the building.")
            )

        model_frame = classifier.predict_proba.call_args.args[0]
        self.assertEqual(list(model_frame.columns), list(FEATURE_COLUMNS))
        self.assertTrue(model_frame.iloc[0].isna().all())
        self.assertTrue(report.requires_human_dispatcher_review)
        serialized = ReportGenerator.to_dict(report)
        text_report = serialized.get("text")
        self.assertIsNotNone(text_report)
        assert text_report is not None
        self.assertEqual(text_report["source"], "direct_text")
        self.assertEqual(
            text_report["raw_text"],
            "Smoke inside the building.",
        )
        self.assertIn("incident_type", text_report)
        self.assertNotIn("source", serialized)
        self.assertEqual(text_report["trapped"], "N/A")
        self.assertEqual(text_report["injuries"], "N/A")

    def test_models_initialize_once_and_use_configured_device(self):
        classifier = FakeZeroShotClassifier()
        ner = Mock(return_value=[])
        factory = Mock(side_effect=[classifier, ner])
        extractor = DistilBERTNERModel(
            device="cuda",
            pipeline_factory=factory,
        )

        extractor.extract_incident_info("Smoke in a building.", "direct_text")
        extractor.extract_incident_info("Another building fire.", "transcript")

        self.assertEqual(factory.call_count, 2)
        self.assertEqual(
            factory.call_args_list[0].args[0],
            "zero-shot-classification",
        )
        self.assertEqual(
            factory.call_args_list[0].kwargs["model"],
            "typeform/distilbert-base-uncased-mnli",
        )
        self.assertEqual(
            factory.call_args_list[1].args[0],
            "token-classification",
        )
        self.assertEqual(factory.call_args_list[0].kwargs["device"], "cuda")
        self.assertEqual(factory.call_args_list[1].kwargs["device"], "cuda")


if __name__ == "__main__":
    unittest.main()
