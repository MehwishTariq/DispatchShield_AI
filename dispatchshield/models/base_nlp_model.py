"""Abstract base class for NLP models."""

from abc import ABC, abstractmethod
from typing import Mapping


ModelOutput = Mapping[str, object]


class BaseNLPModel(ABC):
    """Common contract for text-processing models."""

    # Process incident text and return its extracted features.
    @abstractmethod
    def process(self, text: str) -> ModelOutput:
        """Process text and return named features."""
