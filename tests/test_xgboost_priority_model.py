import unittest
from unittest.mock import patch

import numpy as np

from dispatchshield.domain.results import PriorityPrediction
from dispatchshield.engine.strategies.xgboost_priority_model import (
    CLASS_INDEX_TO_PRIORITY,
    FEATURE_COLUMNS,
    MODEL_PATH,
    XGBoostPriorityModel,
)


class XGBoostPriorityModelTests(unittest.TestCase):
    @patch("dispatchshield.engine.strategies.xgboost_priority_model.XGBClassifier")
    def test_builds_ordered_frame_with_numeric_codes_and_nan(
        self,
        classifier_factory,
    ) -> None:
        model = classifier_factory.return_value
        model.predict_proba.return_value = np.array([[0.7, 0.1, 0.1, 0.1]])
        strategy = XGBoostPriorityModel()
        model.load_model.assert_called_once_with(MODEL_PATH)

        features = {
            "severity": 0.7,
            "distress_level": "High",
            "distress_confidence": None,
        }
        prediction = strategy.predict(features)

        frame = model.predict_proba.call_args.args[0]
        self.assertEqual(list(frame.columns), list(FEATURE_COLUMNS))
        self.assertEqual(frame.loc[0, "severity"], 0.7)
        self.assertEqual(frame.loc[0, "distress_level"], 2)
        self.assertTrue(np.isnan(frame.loc[0, "vision_confidence"]))
        self.assertTrue(np.isnan(frame.loc[0, "distress_confidence"]))
        self.assertEqual(features["distress_level"], "High")
        self.assertEqual(
            prediction,
            PriorityPrediction(priority_probability=0.7, priority_tier="P1"),
        )

    @patch("dispatchshield.engine.strategies.xgboost_priority_model.XGBClassifier")
    def test_maps_predicted_classes_to_tier_probabilities(
        self,
        classifier_factory,
    ) -> None:
        model = classifier_factory.return_value
        strategy = XGBoostPriorityModel()

        for class_index, priority in CLASS_INDEX_TO_PRIORITY.items():
            with self.subTest(class_index=class_index):
                probabilities = np.full(4, 0.05)
                probabilities[class_index] = 0.85
                model.predict_proba.return_value = np.array([probabilities])
                self.assertEqual(
                    strategy.predict({}),
                    PriorityPrediction(
                        priority_probability=0.85,
                        priority_tier=priority,
                    ),
                )

    @patch("dispatchshield.engine.strategies.xgboost_priority_model.XGBClassifier")
    def test_rejects_invalid_model_features(self, classifier_factory) -> None:
        strategy = XGBoostPriorityModel()

        with self.assertRaises(ValueError):
            strategy.predict({"distress_level": "unknown"})
        with self.assertRaises(ValueError):
            strategy.predict({"severity": 1.2})


if __name__ == "__main__":
    unittest.main()
