
"""Abstract base type for audio speech-recognition models."""

from abc import abstractmethod

from dispatchshield.models.base_audio_model import AudioInput, BaseAudioModel, ModelOutput


class AudioASRModel(BaseAudioModel):
    """Abstract specialization for audio-to-text models."""

    # Transcribe the supplied audio source.
    @abstractmethod
    def process(self, audio: AudioInput) -> ModelOutput:
        pass