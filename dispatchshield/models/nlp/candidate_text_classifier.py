"""Classifier contract and Hugging Face zero-shot adapter for incident text."""

from typing import Callable, Mapping, Optional, Protocol, Sequence, cast

from dispatchshield.utilities import best_scored_label, resolve_inference_device


_Pipeline = Callable[..., object]


class CandidateTextClassifier(Protocol):
    """Contract for interchangeable zero-shot or fine-tuned text classifiers."""

    # Score the supplied candidates for one incident text.
    def classify(
        self,
        text: str,
        candidate_labels: Sequence[str],
    ) -> tuple[str, float]:
        """Return the highest-scoring candidate label and its confidence."""
        ...


class ZeroShotCandidateClassifier:
    """Adapt a Hugging Face zero-shot pipeline to the classifier contract."""

    MODEL_ID = "typeform/distilbert-base-uncased-mnli"

    # Store model configuration and defer pipeline construction until inference.
    def __init__(
        self,
        device: Optional[str] = None,
        pipeline_factory: Optional[Callable[..., _Pipeline]] = None,
    ) -> None:
        if device is not None and device not in ("cpu", "cuda"):
            raise ValueError("Text classifier device must be 'cpu' or 'cuda'.")
        self._device = device
        self._pipeline_factory = pipeline_factory
        self._pipeline: Optional[_Pipeline] = None

    # Return the top candidate and its validated score from the zero-shot pipeline.
    def classify(
        self,
        text: str,
        candidate_labels: Sequence[str],
    ) -> tuple[str, float]:
        self._ensure_pipeline()
        if self._pipeline is None:
            raise RuntimeError("Zero-shot classifier pipeline was not initialized.")
        response = self._pipeline(
            text,
            candidate_labels=list(candidate_labels),
            hypothesis_template="This incident involves {}.",
        )
        if not isinstance(response, Mapping):
            raise TypeError("Zero-shot classifier must return a mapping.")
        return best_scored_label(response)

    # Load and cache the configured Hugging Face zero-shot pipeline.
    def _ensure_pipeline(self) -> None:
        if self._pipeline is not None:
            return
        pipeline_factory = self._pipeline_factory
        if pipeline_factory is None:
            from transformers import pipeline

            pipeline_factory = cast(Callable[..., _Pipeline], pipeline)
            self._pipeline_factory = pipeline_factory
        if self._device is None:
            self._device = resolve_inference_device()
        self._pipeline = pipeline_factory(
            "zero-shot-classification",
            model=self.MODEL_ID,
            device=self._device,
        )
