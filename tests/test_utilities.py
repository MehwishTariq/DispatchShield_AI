import math
import unittest
from unittest.mock import patch

from dispatchshield.utilities import (
    best_scored_label,
    distress_level_code,
    normalized_feature,
    resolve_inference_device,
)


class SharedFeatureUtilityTests(unittest.TestCase):
    def test_normalized_feature_can_preserve_missing_values(self) -> None:
        self.assertEqual(normalized_feature({"severity": 0.7}, "severity"), 0.7)
        self.assertTrue(
            math.isnan(
                normalized_feature(
                    {"severity": None},
                    "severity",
                    allow_missing=True,
                )
            )
        )
        with self.assertRaises(ValueError):
            normalized_feature({"severity": None}, "severity")

    def test_distress_level_code_normalizes_labels_and_class_codes(self) -> None:
        self.assertEqual(distress_level_code(" High "), 2)
        self.assertEqual(distress_level_code(1), 1)
        self.assertIsNone(distress_level_code(float("nan")))
        with self.assertRaises(ValueError):
            distress_level_code("unknown")

    def test_classifier_response_returns_valid_top_label_and_score(self) -> None:
        self.assertEqual(
            best_scored_label(
                {"labels": ["fire", "other"], "scores": [0.8, 0.2]}
            ),
            ("fire", 0.8),
        )
        with self.assertRaises(ValueError):
            best_scored_label(
                {"labels": ["fire"], "scores": [float("nan")]}
            )

    def test_inference_device_respects_explicit_device_and_auto_selects_cuda(self) -> None:
        self.assertEqual(resolve_inference_device("cpu"), "cpu")
        with patch("torch.cuda.is_available", return_value=True):
            self.assertEqual(resolve_inference_device(), "cuda")


if __name__ == "__main__":
    unittest.main()
