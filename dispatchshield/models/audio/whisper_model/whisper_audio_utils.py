"""Shared audio decoding and feature preparation for Whisper models."""

from typing import Any

from dispatchshield.models.base_audio_model import AudioInput

SAMPLE_RATE = 16000
CHUNK_SECONDS = 30


# Decode and convert audio into Whisper-compatible mel-spectrogram features.
def prepare_whisper_features(
    audio: AudioInput,
    processor: Any,
    device: str,
) -> Any:
    """Decode audio, resample to Whisper's input rate, and create features."""
    import torch

    chunks = load_whisper_audio_chunks(audio)
    inputs = processor(
        chunks,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt",
    )
    return inputs.input_features.to(torch.device(device))


# Resample audio to mono 16 kHz and split it into Whisper-sized chunks.
def load_whisper_audio_chunks(audio: AudioInput) -> list[Any]:
    """Decode an audio file into mono 16 kHz chunks of at most 30 seconds."""
    import av
    import numpy as np

    chunks = []
    resampler = av.AudioResampler(
        format="fltp",
        layout="mono",
        rate=SAMPLE_RATE,
    )
    with av.open(str(audio)) as container:
        if not container.streams.audio:
            raise ValueError(f"No audio stream found in {audio}.")
        for frame in container.decode(container.streams.audio[0]):
            chunks.extend(
                output.to_ndarray().reshape(-1)
                for output in resampler.resample(frame)
            )
        chunks.extend(
            output.to_ndarray().reshape(-1)
            for output in resampler.resample(None)
        )

    if not chunks:
        raise ValueError(f"No audio samples found in {audio}.")

    samples = np.concatenate(chunks).astype(np.float32, copy=False)
    chunk_size = SAMPLE_RATE * CHUNK_SECONDS
    return [
        samples[start : start + chunk_size]
        for start in range(0, len(samples), chunk_size)
    ]
