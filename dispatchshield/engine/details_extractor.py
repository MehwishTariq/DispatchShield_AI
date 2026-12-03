"""Aggregates source metadata and model outputs into incident features."""

from typing import Iterable, Mapping

from dispatchshield.domain.results import IncidentPayload


class DetailsExtractor:
    """Combines metadata and model outputs without overwriting features."""

    def extract(
        self,
        payload: IncidentPayload,
        model_outputs: Iterable[Mapping[str, object]],
    ) -> dict[str, object]:
        features = dict(payload.metadata)
        if payload.text is not None:
            if "text" in features:
                raise ValueError("Duplicate extracted feature: text.")
            features["text"] = payload.text

        for output in model_outputs:
            duplicate_keys = features.keys() & output.keys()
            if duplicate_keys:
                duplicates = ", ".join(sorted(duplicate_keys))
                raise ValueError(f"Duplicate extracted feature(s): {duplicates}.")
            features.update(output)

        return features
