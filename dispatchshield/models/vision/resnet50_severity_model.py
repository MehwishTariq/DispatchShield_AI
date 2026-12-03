"""ResNet50 severity model adapter."""

from pathlib import Path
from typing import Callable, Mapping, Union

from dispatchshield.models.base_vision_model import BaseVisionModel, ImageInput, ModelOutput


class ResNet50SeverityModel(BaseVisionModel):
    """Vision model backed by a configured ResNet50 severity predictor."""

    def __init__(
        self,
        predictor: Callable[[ImageInput], Mapping[str, object]],
    ) -> None:
        self._predictor = predictor

    def process(self, image: Union[str, Path]) -> ModelOutput:
        return self._predictor(image)
