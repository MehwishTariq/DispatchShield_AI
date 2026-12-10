"""DistilBERT zero-shot incident classification and location extraction."""

import string
from dataclasses import asdict, dataclass, field
from typing import Callable, Literal, Mapping, Optional, Protocol, Sequence, TypeVar, cast

from dispatchshield.models.base_nlp_model import BaseNLPModel, ModelOutput
from dispatchshield.utilities import best_scored_label, resolve_inference_device


IncidentType = Literal[
    "structural_fire",
    "wildfire",
    "smoke_gas",
    "other",
    "unknown",
]
IncidentSetting = Literal["indoor", "outdoor", "unknown"]
TextSource = Literal["transcript", "direct_text"]
_Pipeline = Callable[..., object]
_Choice = TypeVar("_Choice")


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


@dataclass
class ExtractedTextInfo:
    """Typed incident facts extracted from an exact source text."""

    raw_text: str
    source: TextSource
    incident_type: IncidentType = "unknown"
    setting: IncidentSetting = "unknown"
    location_mentions: list[str] = field(default_factory=list)
    trapped: bool = False
    injuries: bool = False
    urgent_cues: list[str] = field(default_factory=list)

    # Serialize extracted attributes for inclusion in the dispatcher report.
    def as_dict(self) -> dict[str, object]:
        """Return a JSON-ready copy of the extracted incident details."""
        return asdict(self)


class _ZeroShotCandidateClassifier:
    """Adapt a Hugging Face zero-shot pipeline to the classifier contract."""

    # Wrap the Hugging Face pipeline used by the default classifier backend.
    def __init__(self, pipeline: _Pipeline) -> None:
        self._pipeline = pipeline

    # Return the top candidate and its validated score from the zero-shot pipeline.
    def classify(
        self,
        text: str,
        candidate_labels: Sequence[str],
    ) -> tuple[str, float]:
        response = self._pipeline(
            text,
            candidate_labels=list(candidate_labels),
            hypothesis_template="This incident involves {}.",
        )
        if not isinstance(response, Mapping):
            raise TypeError("Zero-shot classifier must return a mapping.")
        return best_scored_label(response)


_INCIDENT_CANDIDATES: dict[str, IncidentType] = {
    "structural fire or building fire": "structural_fire",
    "wildfire or outdoor brush fire": "wildfire",
    "smoke or gas hazard": "smoke_gas",
    "other incident": "other",
}
_SETTING_CANDIDATES: dict[str, IncidentSetting] = {
    "indoor or inside a building": "indoor",
    "outdoor or outside": "outdoor",
}
_BINARY_CANDIDATES = {
    "trapped": (
        "people are trapped or cannot exit",
        "no one is trapped and everyone can exit",
    ),
    "injuries": (
        "someone is injured or burned",
        "no one is injured or burned",
    ),
}
_URGENT_CANDIDATES = {
    "no fire trucks or response units on scene": (
        "no fire trucks or response units are on scene",
        "fire trucks or response units are already on scene",
    ),
    "fire spreading rapidly": (
        "the fire is spreading rapidly",
        "the fire is not spreading rapidly",
    ),
}
_LOCATION_PUNCTUATION = string.punctuation + " \t\n\r"


class DistilBERTNERModel(BaseNLPModel):
    """Extract incident facts with cached zero-shot and NER pipelines."""

    ZERO_SHOT_MODEL = "typeform/distilbert-base-uncased-mnli"
    NER_MODEL = "dslim/bert-base-NER"
    TYPE_THRESHOLD = 0.55
    FLAG_THRESHOLD = 0.60

    # Store optional backends and defer loading Hugging Face pipelines until needed.
    def __init__(
        self,
        device: Optional[str] = None,
        classifier: Optional[CandidateTextClassifier] = None,
        ner_pipeline: Optional[_Pipeline] = None,
        pipeline_factory: Optional[Callable[..., _Pipeline]] = None,
    ) -> None:
        if device is not None and device not in ("cpu", "cuda"):
            raise ValueError("Text extractor device must be 'cpu' or 'cuda'.")
        self._device = device
        self._classifier = classifier
        self._ner_pipeline = ner_pipeline
        self._pipeline_factory = pipeline_factory

    # Process caller-provided text through the shared NLP model interface.
    def process(self, text: str) -> ModelOutput:
        """Extract facts from direct caller text through the NLP model contract."""
        return self.process_with_source(text, "direct_text")

    # Preserve whether the input came from a Whisper transcript or caller text.
    def process_with_source(self, text: Optional[str], source: TextSource) -> ModelOutput:
        """Process text while preserving whether it came from audio or a caller."""
        return {
            "extracted_text_info": self.extract_incident_info(text, source).as_dict()
        }

    # Classify incident details and extract locations without loading models for blank text.
    def extract_incident_info(
        self,
        text: Optional[str],
        source: TextSource,
    ) -> ExtractedTextInfo:
        """Return incident facts, skipping model initialization for empty text."""
        if text is None or len(text.strip()) < 2:
            return ExtractedTextInfo(
                raw_text=(text or "").strip(),
                source=source,
            )

        self._ensure_components()
        incident_type = self._classify_choice(
            text,
            _INCIDENT_CANDIDATES,
            self.TYPE_THRESHOLD,
        ) or "unknown"
        setting = self._classify_choice(
            text,
            _SETTING_CANDIDATES,
            self.TYPE_THRESHOLD,
        ) or "unknown"
        result = ExtractedTextInfo(
            raw_text=text,
            source=source,
            incident_type=incident_type,
            setting=setting,
        )

        result.trapped = self._classify_flag(text, *_BINARY_CANDIDATES["trapped"])
        result.injuries = self._classify_flag(text, *_BINARY_CANDIDATES["injuries"])
        result.urgent_cues = [
            cue
            for cue, candidates in _URGENT_CANDIDATES.items()
            if self._classify_flag(text, *candidates)
        ]
        result.location_mentions = self._extract_locations(text)
        return result

    # Initialize missing classifier and NER pipelines once for this model instance.
    def _ensure_components(self) -> None:
        if self._classifier is not None and self._ner_pipeline is not None:
            return
        pipeline_factory = self._pipeline_factory
        if pipeline_factory is None:
            from transformers import pipeline

            pipeline_factory = cast(Callable[..., _Pipeline], pipeline)
            self._pipeline_factory = pipeline_factory
        if self._device is None:
            self._device = resolve_inference_device()
        if self._classifier is None:
            classifier_pipeline = pipeline_factory(
                "zero-shot-classification",
                model=self.ZERO_SHOT_MODEL,
                device=self._device,
            )
            self._classifier = _ZeroShotCandidateClassifier(classifier_pipeline)
        if self._ner_pipeline is None:
            self._ner_pipeline = pipeline_factory(
                "token-classification",
                model=self.NER_MODEL,
                aggregation_strategy="simple",
                device=self._device,
            )

    # Select a candidate class only when its confidence meets the requested threshold.
    def _classify_choice(
        self,
        text: str,
        candidates: Mapping[str, _Choice],
        threshold: float,
    ) -> Optional[_Choice]:
        if self._classifier is None:
            raise RuntimeError("Incident text classifier was not initialized.")
        label, score = self._classifier.classify(text, list(candidates))
        if score < threshold:
            return None
        return candidates.get(label)

    # Return whether the positive candidate is sufficiently more likely than its opposite.
    def _classify_flag(self, text: str, positive: str, negative: str) -> bool:
        if self._classifier is None:
            raise RuntimeError("Incident text classifier was not initialized.")
        label, score = self._classifier.classify(text, [positive, negative])
        return label == positive and score >= self.FLAG_THRESHOLD

    # Collect cleaned, deduplicated location and place spans from NER output.
    def _extract_locations(self, text: str) -> list[str]:
        if self._ner_pipeline is None:
            raise RuntimeError("Location NER pipeline was not initialized.")
        entities = self._ner_pipeline(text)
        if not isinstance(entities, list):
            raise TypeError("Location NER pipeline must return a list of entities.")

        locations: list[str] = []
        seen: set[str] = set()
        for entity in entities:
            if not isinstance(entity, Mapping):
                raise TypeError("Location NER entries must be mappings.")
            label = entity.get("entity_group", entity.get("entity"))
            if not isinstance(label, str):
                continue
            label = label.rsplit("-", maxsplit=1)[-1]
            if label not in ("LOC", "MISC"):
                continue
            word = entity.get("word")
            if not isinstance(word, str):
                continue
            location = word.strip(_LOCATION_PUNCTUATION)
            normalized = location.casefold()
            if location and normalized not in seen:
                seen.add(normalized)
                locations.append(location)
        return locations
