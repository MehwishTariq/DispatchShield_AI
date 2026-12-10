"""DistilBERT zero-shot incident classification and location extraction."""

from dataclasses import asdict, dataclass, field
from typing import Callable, Mapping, Optional, TypeVar

from dispatchshield.models.base_nlp_model import BaseNLPModel, ModelOutput
from dispatchshield.models.nlp.candidate_text_classifier import (
    CandidateTextClassifier,
    ZeroShotCandidateClassifier,
)
from dispatchshield.models.nlp.location_ner_extractor import LocationNERExtractor
from dispatchshield.models.nlp.zeroshot_classifier_candidates import (
    ConditionField,
    ConditionStatus,
    IncidentSetting,
    IncidentType,
    TextSource,
    ZeroShotClassifierCandidates,
)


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
    trapped: ConditionStatus = "N/A"
    injuries: ConditionStatus = "N/A"
    urgent_cues: list[str] = field(default_factory=list)

    # Serialize extracted attributes for inclusion in the dispatcher report.
    def as_dict(self) -> dict[str, object]:
        """Return a JSON-ready copy of the extracted incident details."""
        return asdict(self)


class DistilBERTNERModel(BaseNLPModel):
    """Classify incident text and coordinate extraction of its structured facts."""

    TYPE_THRESHOLD = 0.55
    FLAG_THRESHOLD = 0.60

    # Store optional backends and defer loading Hugging Face pipelines until needed.
    def __init__(
        self,
        device: Optional[str] = None,
        classifier: Optional[CandidateTextClassifier] = None,
        ner_pipeline: Optional[_Pipeline] = None,
        pipeline_factory: Optional[Callable[..., _Pipeline]] = None,
        candidates: Optional[ZeroShotClassifierCandidates] = None,
    ) -> None:
        if device is not None and device not in ("cpu", "cuda"):
            raise ValueError("Text extractor device must be 'cpu' or 'cuda'.")
        self._classifier = (
            classifier
            if classifier is not None
            else ZeroShotCandidateClassifier(
                device=device,
                pipeline_factory=pipeline_factory,
            )
        )
        self._candidates = candidates or ZeroShotClassifierCandidates()
        self._location_extractor = LocationNERExtractor(
            device=device,
            ner_pipeline=ner_pipeline,
            pipeline_factory=pipeline_factory,
        )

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

        incident_type = self._classify_choice(
            text,
            self._candidates.get_incident_candidates(),
            self.TYPE_THRESHOLD,
        ) or "unknown"
        setting = self._classify_choice(
            text,
            self._candidates.get_setting_candidates(),
            self.TYPE_THRESHOLD,
        ) or "unknown"
        result = ExtractedTextInfo(
            raw_text=text,
            source=source,
            incident_type=incident_type,
            setting=setting,
        )

        result.trapped = self._classify_condition(
            text,
            "trapped",
        )
        result.injuries = self._classify_condition(
            text,
            "injuries",
        )
        result.urgent_cues = [
            cue
            for cue, candidates in self._candidates.get_urgent_candidates().items()
            if self._classify_flag(text, *candidates)
        ]
        result.location_mentions = self._location_extractor.extract_locations(text)
        return result

    # Select a candidate class only when its confidence meets the requested threshold.
    def _classify_choice(
        self,
        text: str,
        candidates: Mapping[str, _Choice],
        threshold: float,
    ) -> Optional[_Choice]:
        label, score = self._classifier.classify(text, list(candidates))
        if score < threshold:
            return None
        return candidates.get(label)

    # Return whether the positive candidate is sufficiently more likely than its opposite.
    def _classify_flag(self, text: str, positive: str, negative: str) -> bool:
        label, score = self._classifier.classify(text, [positive, negative])
        return label == positive and score >= self.FLAG_THRESHOLD

    # Return Yes, No, or N/A after checking whether the condition is mentioned.
    def _classify_condition(
        self,
        text: str,
        field: ConditionField,
    ) -> ConditionStatus:
        if not self._candidates.is_condition_mentioned(text, field):
            return "N/A"
        positive, negative = self._candidates.get_condition_candidates(field)
        label, score = self._classifier.classify(text, [positive, negative])
        if score < self.FLAG_THRESHOLD:
            return "N/A"
        if label == positive:
            return "Yes"
        if label == negative:
            return "No"
        return "N/A"
