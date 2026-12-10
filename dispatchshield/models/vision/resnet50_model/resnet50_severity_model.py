"""ResNet50 image-classification model for fire severity."""

from pathlib import Path
from typing import Optional

import torch
from PIL import Image
from transformers import AutoModelForImageClassification, ConvNextImageProcessor

from dispatchshield.models.base_vision_model import BaseVisionModel, ImageInput, ModelOutput
from dispatchshield.utilities import resolve_inference_device

MODEL_PATH = (
    Path(__file__).parent
    / "fine_tuned_config"
    / "resnet50-fire-severity_classifier"
)
SEVERITY_SCORES = {"low": 0.0, "medium": 0.5, "high": 1.0}


class ResNet50SeverityModel(BaseVisionModel):
    """Classify an image with the bundled fine-tuned ResNet50 weights."""

    # Resolve the inference device and load the processor and bundled classifier.
    def __init__(self, device: Optional[str] = None) -> None:
        self._device = resolve_inference_device(device)
        self._processor = ConvNextImageProcessor.from_pretrained(
            MODEL_PATH,
            local_files_only=True,
        )
        self._model = AutoModelForImageClassification.from_pretrained(
            MODEL_PATH,
            local_files_only=True,
        )
        self._model.to(self._device)
        self._model.eval()

    # Run image inference and return normalized severity and confidence fields.
    def process(self, image: ImageInput) -> ModelOutput:
        with Image.open(image) as source:
            inputs = self._processor(
                images=source.convert("RGB"),
                return_tensors="pt",
            ).to(self._device)

        with torch.inference_mode():
            logits = self._model(**inputs).logits
            probabilities = torch.softmax(logits, dim=-1)[0]

        class_index = int(probabilities.argmax().item())
        severity_label = self._model.config.id2label[class_index]
        try:
            severity = SEVERITY_SCORES[severity_label.casefold()]
        except KeyError as error:
            raise ValueError(
                f"Unsupported severity label from model: {severity_label!r}."
            ) from error

        return {
            "severity": severity,
            "severity_label": severity_label,
            "confidence": float(probabilities[class_index].item()),
        }
