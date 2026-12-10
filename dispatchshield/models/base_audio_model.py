"""Abstract base class for audio models."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Mapping, Union


AudioInput = Union[str, Path]
ModelOutput = Mapping[str, object]


class BaseAudioModel(ABC):
    """Common contract for audio-processing models."""

    # Process an audio source and return its extracted features.
    @abstractmethod
    def process(self, audio: AudioInput) -> ModelOutput:
        """Process an audio source and return named features."""

    # Release cached resources when a later pipeline stage needs the memory.
    def release(self) -> None:
        """Release model resources after processing when supported."""
        return None
