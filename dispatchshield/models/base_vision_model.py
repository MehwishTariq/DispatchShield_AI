"""Abstract base class for vision models."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Mapping, Union


ImageInput = Union[str, Path]
ModelOutput = Mapping[str, object]


class BaseVisionModel(ABC):
    """Common contract for image-processing models."""

    # Process an image source and return its extracted features.
    @abstractmethod
    def process(self, image: ImageInput) -> ModelOutput:
        """Process an image and return named features."""
