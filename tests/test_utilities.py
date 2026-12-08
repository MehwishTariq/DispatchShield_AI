import math
import unittest

from dispatchshield.utilities import distress_level_code, normalized_feature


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


if __name__ == "__main__":
    unittest.main()
