"""Audio model-provider interface."""

from typing import Any, Protocol


DISTRESS_LABELS = ("Low", "Medium", "High")

TranscriptionResources = tuple[Any, Any, str]
DistressClassifierResources = tuple[Any, Any, Any, str]


class IAudioEngine(Protocol):
    """Provides task-specific model resources backed by a shared audio engine."""

    def get_transcription_model(self) -> TranscriptionResources:
        """Return the Whisper model, processor, and inference device."""

    def get_distress_classifier_model(self) -> DistressClassifierResources:
        """Return the Whisper model, classifier, processor, and device."""
