"""Extract and normalize locations using a token-classification NER pipeline."""

import string
from typing import Callable, Mapping, Optional, cast

from dispatchshield.utilities import resolve_inference_device


_Pipeline = Callable[..., object]
_LOCATION_PUNCTUATION = string.punctuation + " \t\n\r"


class LocationNERExtractor:
    """Own the lifecycle and post-processing of location NER inference."""

    MODEL_ID = "dslim/bert-base-NER"

    # Store optional pipeline dependencies and defer NER model loading.
    def __init__(
        self,
        device: Optional[str] = None,
        ner_pipeline: Optional[_Pipeline] = None,
        pipeline_factory: Optional[Callable[..., _Pipeline]] = None,
    ) -> None:
        self._device = device
        self._ner_pipeline = ner_pipeline
        self._pipeline_factory = pipeline_factory

    # Extract location-like entities and deduplicate normalized spans.
    def extract_locations(self, text: str) -> list[str]:
        """Return cleaned LOC and MISC entity spans in source order."""
        self._ensure_pipeline()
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

    # Initialize the NER pipeline once using the configured inference device.
    def _ensure_pipeline(self) -> None:
        if self._ner_pipeline is not None:
            return
        pipeline_factory = self._pipeline_factory
        if pipeline_factory is None:
            from transformers import pipeline

            pipeline_factory = cast(Callable[..., _Pipeline], pipeline)
            self._pipeline_factory = pipeline_factory
        if self._device is None:
            self._device = resolve_inference_device()
        self._ner_pipeline = pipeline_factory(
            "token-classification",
            model=self.MODEL_ID,
            aggregation_strategy="simple",
            device=self._device,
        )
