"""Whisper implementation of the audio distress model."""

from dispatchshield.models.audio.audio_distress_model import AudioDistressModel
from dispatchshield.models.audio.audio_engine import DISTRESS_LABELS, IAudioEngine
from dispatchshield.models.audio.whisper_model.whisper_audio_utils import prepare_whisper_features
from dispatchshield.models.base_audio_model import AudioInput, ModelOutput


class WhisperDistressModel(AudioDistressModel):
    """Classifies audio using the distress model supplied by an engine."""

    # Retain the shared engine that supplies Whisper and classifier resources.
    def __init__(self, audio_engine: IAudioEngine) -> None:
        self._audio_engine = audio_engine

    # Delegate shared-model cleanup to the audio engine.
    def release(self) -> None:
        """Release cached resources held by the shared audio engine."""
        self._audio_engine.release()

    # Classify each audio chunk and aggregate its distress probabilities.
    def process(self, audio: AudioInput) -> ModelOutput:
        import torch

        model, classifier, processor, device = (
            self._audio_engine.get_distress_classifier_model()
        )
        input_features = prepare_whisper_features(audio, processor, device)
        with torch.inference_mode():
            encoder_output = model.model.encoder(
                input_features,
                return_dict=True,
            )
            pooled_features = encoder_output.last_hidden_state.mean(dim=1)
            chunk_probabilities = torch.softmax(
                classifier(pooled_features),
                dim=-1,
            )
            probabilities = chunk_probabilities.mean(dim=0)
            class_index = int(probabilities.argmax().item())

        return {
            "distress_level": DISTRESS_LABELS[class_index],
            "distress_confidence": float(probabilities[class_index].item()),
            "distress_probabilities": {
                label: float(probability.item())
                for label, probability in zip(DISTRESS_LABELS, probabilities)
            },
        }
