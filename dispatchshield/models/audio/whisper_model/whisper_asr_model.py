"""Whisper implementation of the audio ASR model."""

from dispatchshield.models.audio.audio_asr_model import AudioASRModel
from dispatchshield.models.audio.audio_engine import IAudioEngine
from dispatchshield.models.audio.whisper_model.whisper_audio_utils import prepare_whisper_features
from dispatchshield.models.base_audio_model import AudioInput, ModelOutput


class WhisperASRModel(AudioASRModel):
    """Transcribes audio using the transcription model supplied by an engine."""

    # Retain the shared engine that supplies Whisper resources.
    def __init__(self, audio_engine: IAudioEngine) -> None:
        self._audio_engine = audio_engine

    # Delegate shared-model cleanup to the audio engine.
    def release(self) -> None:
        """Release cached resources held by the shared audio engine."""
        self._audio_engine.release()

    # Prepare audio features, generate transcript tokens, and decode the transcript.
    def process(self, audio: AudioInput) -> ModelOutput:
        import torch

        model, processor, device = self._audio_engine.get_transcription_model()
        input_features = prepare_whisper_features(audio, processor, device)
        with torch.inference_mode():
            generated_ids = model.generate(
                input_features,
                num_beams=1,
                task="transcribe",
            )
            transcripts = processor.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
        return {
            "transcript": " ".join(text.strip() for text in transcripts).strip()
        }
