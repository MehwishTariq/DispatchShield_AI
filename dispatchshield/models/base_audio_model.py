"""Abstract base class for audio models."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Mapping, Union


AudioInput = Union[str, Path]
ModelOutput = Mapping[str, object]


class BaseAudioModel(ABC):
    """Common contract for audio-processing models."""

    @abstractmethod
    def process(self, audio: AudioInput) -> ModelOutput:
        """Process an audio source and return named features."""
