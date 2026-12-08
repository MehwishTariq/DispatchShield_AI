"""Shared Whisper model provider for transcription and distress detection."""

import json
from pathlib import Path
from typing import Any, Optional

from dispatchshield.models.audio.audio_engine import (
    DISTRESS_LABELS,
    DistressClassifierResources,
    IAudioEngine,
    TranscriptionResources,
)


class WhisperEngine(IAudioEngine):
    """Loads Whisper once and provides task-specific wrappers over its encoder."""

    MODEL_ID = "openai/whisper-small"

    def __init__(
        self,
        device: Optional[str] = None,
        beam_size: int = 1,
        models_dir: Optional[Path] = None,
    ) -> None:
        self._models_dir = models_dir or (
            Path(__file__).resolve().parent / "fine_tuned_config"
        )
        self._model_dir = self._models_dir / "whisper_small_multitask"
        self._hf_cache = self._models_dir / "huggingface_cache"
        self._classifier_checkpoint = (
            self._models_dir / "whisper_distress_classifier.pt"
        )
        self._requested_device = device or "auto"
        self._beam_size = beam_size
        self._loaded_whisper_instance: Any = None
        self._transcription_resources: Optional[TranscriptionResources] = None
        self._distress_classifier_resources: Optional[DistressClassifierResources] = None

    def get_transcription_model(self) -> TranscriptionResources:
        self._load()
        if self._transcription_resources is None:
            raise RuntimeError("Whisper transcription model was not initialized.")
        return self._transcription_resources

    def get_distress_classifier_model(self) -> DistressClassifierResources:
        self._load()
        if self._distress_classifier_resources is None:
            raise RuntimeError("Whisper distress classifier was not initialized.")
        return self._distress_classifier_resources

    def _load(self) -> None:
        if self._loaded_whisper_instance is not None:
            return

        import torch
        device = self._resolve_device(torch)
        model, processor, use_saved_model = self._load_whisper_assets()
        classifier = self._load_distress_classifier(model, use_saved_model, torch)
        self._prepare_for_inference(model, classifier, device)
        if not use_saved_model:
            self._save_model(model, processor, classifier, torch)

        self._cache_resources(model, classifier, processor, device)

    def _load_whisper_assets(self) -> tuple[Any, Any, bool]:
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self._models_dir.mkdir(parents=True, exist_ok=True)
        use_saved_model = self._has_saved_model()
        model_source = str(self._model_dir) if use_saved_model else self.MODEL_ID
        if use_saved_model:
            model = WhisperForConditionalGeneration.from_pretrained(model_source)
            processor = WhisperProcessor.from_pretrained(model_source)
        else:
            cache_dir = str(self._hf_cache)
            model = WhisperForConditionalGeneration.from_pretrained(
                model_source,
                cache_dir=cache_dir,
            )
            processor = WhisperProcessor.from_pretrained(
                model_source,
                cache_dir=cache_dir,
            )
        return model, processor, use_saved_model

    def _load_distress_classifier(
        self,
        model: Any,
        use_saved_model: bool,
        torch: Any,
    ) -> Any:
        from torch import nn

        checkpoint = (
            self._model_dir / "distress_classifier.pt"
            if use_saved_model
            else self._classifier_checkpoint
        )
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"Distress classifier checkpoint not found: {checkpoint}"
            )

        classifier = nn.Sequential(
            nn.Linear(model.config.d_model, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, len(DISTRESS_LABELS)),
        )
        classifier.load_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=True)
        )
        return classifier

    @staticmethod
    def _prepare_for_inference(model: Any, classifier: Any, device: str) -> None:
        model.to(device)
        model.eval()
        classifier.to(device)
        classifier.eval()

    def _cache_resources(
        self,
        model: Any,
        classifier: Any,
        processor: Any,
        device: str,
    ) -> None:
        self._loaded_whisper_instance = model
        self._transcription_resources = (model, processor, device)
        self._distress_classifier_resources = (
            model,
            classifier,
            processor,
            device,
        )

    def _resolve_device(self, torch: Any) -> str:
        if self._requested_device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self._requested_device

    def _has_saved_model(self) -> bool:
        has_weights = any(
            (self._model_dir / filename).is_file()
            for filename in ("model.safetensors", "pytorch_model.bin")
        )
        has_processor = (
            (self._model_dir / "preprocessor_config.json").is_file()
            and (
                (self._model_dir / "tokenizer.json").is_file()
                or (self._model_dir / "vocab.json").is_file()
            )
        )
        return (
            (self._model_dir / "config.json").is_file()
            and has_weights
            and has_processor
            and (self._model_dir / "distress_classifier.pt").is_file()
        )

    def _save_model(
        self,
        model: Any,
        processor: Any,
        classifier: Any,
        torch: Any,
    ) -> None:
        model.save_pretrained(self._model_dir, safe_serialization=True)
        processor.save_pretrained(self._model_dir)
        torch.save(
            classifier.state_dict(),
            self._model_dir / "distress_classifier.pt",
        )
        with (self._model_dir / "audio_task_config.json").open(
            "w",
            encoding="utf-8",
        ) as config_file:
            json.dump(
                {
                    "model_id": self.MODEL_ID,
                    "distress_labels": DISTRESS_LABELS,
                },
                config_file,
                indent=2,
            )
