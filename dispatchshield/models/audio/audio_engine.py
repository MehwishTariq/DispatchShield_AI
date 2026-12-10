"""Audio model-provider interface."""

from typing import Any, Protocol


DISTRESS_LABELS = ("Low", "Medium", "High")

TranscriptionResources = tuple[Any, Any, str]
DistressClassifierResources = tuple[Any, Any, Any, str]


class IAudioEngine(Protocol):
    """Provides task-specific model resources backed by a shared audio engine."""

    # Return the shared Whisper model, processor, and selected device.
    def get_transcription_model(self) -> TranscriptionResources:
        """Return the Whisper model, processor, and inference device."""

    # Return the shared Whisper model and its distress-classifier resources.
    def get_distress_classifier_model(self) -> DistressClassifierResources:
        """Return the Whisper model, classifier, processor, and device."""

    # Release shared weights after the audio features have been produced.
    def release(self) -> None:
        """Release resources retained by the shared audio engine."""
