"""Abstract base type for audio distress models."""

from abc import abstractmethod

from dispatchshield.models.base_audio_model import AudioInput, BaseAudioModel, ModelOutput


class AudioDistressModel(BaseAudioModel):
    """Abstract specialization for audio distress classification."""

    # Classify distress cues and confidence from the supplied audio.
    @abstractmethod
    def process(self, audio: AudioInput) -> ModelOutput:
        pass