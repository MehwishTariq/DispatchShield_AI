"""DistilBERT zero-shot incident classification and location extraction."""

import string
from dataclasses import asdict, dataclass, field
from typing import Callable, Literal, Mapping, Optional, TypeVar, cast

from dispatchshield.models.base_nlp_model import BaseNLPModel, ModelOutput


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

    def __init__(
        self,
        device: Optional[str] = None,
        zero_shot_classifier: Optional[_Pipeline] = None,
        ner_pipeline: Optional[_Pipeline] = None,
        pipeline_factory: Optional[Callable[..., _Pipeline]] = None,
    ) -> None:
        if device is not None and device not in ("cpu", "cuda"):
            raise ValueError("Text extractor device must be 'cpu' or 'cuda'.")
        self._device = device
        self._zero_shot_classifier = zero_shot_classifier
        self._ner_pipeline = ner_pipeline
        self._pipeline_factory = pipeline_factory

    def process(self, text: str) -> ModelOutput:
        """Extract facts from direct caller text through the NLP model contract."""
        return self.process_with_source(text, "direct_text")

    def process_with_source(self, text: Optional[str], source: TextSource) -> ModelOutput:
        """Process text while preserving whether it came from audio or a caller."""
        return {
            "extracted_text_info": serialize_extracted_text_info(
                self.extract_incident_info(text, source)
            )
        }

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

        self._ensure_pipelines()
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

    def _ensure_pipelines(self) -> None:
        if self._zero_shot_classifier is not None and self._ner_pipeline is not None:
            return
        if self._pipeline_factory is None:
            from transformers import pipeline

            self._pipeline_factory = cast(Callable[..., _Pipeline], pipeline)
        if self._device is None:
            self._device = self._default_device()
        if self._zero_shot_classifier is None:
            self._zero_shot_classifier = self._pipeline_factory(
                "zero-shot-classification",
                model=self.ZERO_SHOT_MODEL,
                device=self._device,
            )
        if self._ner_pipeline is None:
            self._ner_pipeline = self._pipeline_factory(
                "ner",
                model=self.NER_MODEL,
                aggregation_strategy="simple",
                device=self._device,
            )

    def _classify_choice(
        self,
        text: str,
        candidates: Mapping[str, _Choice],
        threshold: float,
    ) -> Optional[_Choice]:
        response = self._run_zero_shot(text, list(candidates))
        label, score = self._best_label(response)
        if score < threshold:
            return None
        return candidates.get(label)

    def _classify_flag(self, text: str, positive: str, negative: str) -> bool:
        response = self._run_zero_shot(text, [positive, negative])
        label, score = self._best_label(response)
        return label == positive and score >= self.FLAG_THRESHOLD

    def _run_zero_shot(
        self,
        text: str,
        candidate_labels: list[str],
    ) -> Mapping[str, object]:
        if self._zero_shot_classifier is None:
            raise RuntimeError("Zero-shot text classifier was not initialized.")
        response = self._zero_shot_classifier(
            text,
            candidate_labels=candidate_labels,
            hypothesis_template="This incident involves {}.",
        )
        if not isinstance(response, Mapping):
            raise TypeError("Zero-shot classifier must return a mapping.")
        return response

    @staticmethod
    def _best_label(response: Mapping[str, object]) -> tuple[str, float]:
        labels = response.get("labels")
        scores = response.get("scores")
        if (
            not isinstance(labels, list)
            or not isinstance(scores, list)
            or not labels
            or len(labels) != len(scores)
            or not isinstance(labels[0], str)
            or isinstance(scores[0], bool)
            or not isinstance(scores[0], (float, int))
        ):
            raise ValueError("Zero-shot classifier returned malformed labels or scores.")
        return labels[0], float(scores[0])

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

    @staticmethod
    def _default_device() -> str:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"


def serialize_extracted_text_info(info: ExtractedTextInfo) -> dict[str, object]:
    """Convert extracted facts to a JSON-compatible dictionary."""
    return asdict(info)
