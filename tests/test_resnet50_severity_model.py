import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from PIL import Image

from dispatchshield.models.vision.resnet50_model.resnet50_severity_model import (
    ResNet50SeverityModel,
)


class FakeImageInputs(dict):
    def to(self, device):
        self.device = device
        return self


class ResNet50SeverityModelTests(unittest.TestCase):
    def test_model_and_inputs_use_the_resolved_inference_device(self):
        processor = Mock()
        inputs = FakeImageInputs(pixel_values="image tensor")
        processor.return_value = inputs
        model = Mock()
        model.config = SimpleNamespace(id2label={1: "High"})
        model.return_value.logits = torch.tensor([[0.1, 0.9]])

        with (
            patch(
                "dispatchshield.models.vision.resnet50_model.resnet50_severity_model.resolve_inference_device",
                return_value="cpu",
            ) as resolve_device,
            patch(
                "dispatchshield.models.vision.resnet50_model.resnet50_severity_model.ConvNextImageProcessor.from_pretrained",
                return_value=processor,
            ),
            patch(
                "dispatchshield.models.vision.resnet50_model.resnet50_severity_model.AutoModelForImageClassification.from_pretrained",
                return_value=model,
            ),
            tempfile.TemporaryDirectory() as directory,
        ):
            image_path = Path(directory) / "incident.png"
            Image.new("RGB", (2, 2)).save(image_path)

            result = ResNet50SeverityModel().process(image_path)

        resolve_device.assert_called_once_with(None)
        model.to.assert_called_once_with("cpu")
        model.eval.assert_called_once_with()
        self.assertEqual(inputs.device, "cpu")
        self.assertEqual(result["severity_label"], "High")
        self.assertEqual(result["severity"], 1.0)


if __name__ == "__main__":
    unittest.main()
