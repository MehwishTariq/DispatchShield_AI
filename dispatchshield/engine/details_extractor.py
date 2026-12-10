"""Aggregates source metadata and model outputs into incident features."""

from typing import Iterable, Mapping

from dispatchshield.domain.results import IncidentPayload, RawFeaturePayload


class DetailsExtractor:
    """Combines metadata and model outputs into a typed feature payload."""

    # Merge source metadata and model outputs, applying defaults and validation.
    def extract(
        self,
        payload: IncidentPayload,
        model_outputs: Iterable[Mapping[str, object]],
    ) -> RawFeaturePayload:
        features = dict(payload.metadata)
        if payload.text is not None:
            if "text" in features:
                raise ValueError("Duplicate extracted feature: text.")
            features["text"] = payload.text

        confidence_values: list[object] = []
        for output in model_outputs:
            normalized_output = dict(output)
            confidence = normalized_output.pop("confidence", None)
            if confidence is not None:
                confidence_values.append(confidence)
                if "severity" in output:
                    normalized_output.setdefault("vision_confidence", confidence)
                if "distress_level" in output:
                    normalized_output.setdefault("distress_confidence", confidence)
            else:
                model_confidence = output.get(
                    "distress_confidence", output.get("vision_confidence")
                )
                if model_confidence is not None:
                    confidence_values.append(model_confidence)

            duplicate_keys = features.keys() & normalized_output.keys()
            if duplicate_keys:
                duplicates = ", ".join(sorted(duplicate_keys))
                raise ValueError(f"Duplicate extracted feature(s): {duplicates}.")
            features.update(normalized_output)

        if confidence_values:
            invalid_confidences = [
                value
                for value in confidence_values
                if isinstance(value, bool) or not isinstance(value, (int, float))
            ]
            if invalid_confidences:
                features["confidence"] = invalid_confidences[0]
            else:
                features["confidence"] = sum(
                    float(value)
                    for value in confidence_values
                    if isinstance(value, (int, float))
                    and not isinstance(value, bool)
                ) / len(confidence_values)
        else:
            features.setdefault("confidence", None)

        defaults: dict[str, object] = {
            "transcript": None,
            "distress_level": None,
            "distress_confidence": None,
            "distress_probabilities": None,
            "severity": None,
            "severity_label": None,
            "vision_confidence": None,
            "text": None,
        }
        for name, value in defaults.items():
            features.setdefault(name, value)

        transcript = features.pop("transcript")
        text = features.pop("text")
        if transcript is not None and not isinstance(transcript, str):
            raise ValueError("Transcript feature must be a string or None.")
        if text is not None and not isinstance(text, str):
            raise ValueError("Text feature must be a string or None.")
        return RawFeaturePayload(
            transcript=transcript,
            distress_level=features.pop("distress_level"),
            distress_confidence=features.pop("distress_confidence"),
            distress_probabilities=features.pop("distress_probabilities"),
            severity=features.pop("severity"),
            severity_label=features.pop("severity_label"),
            vision_confidence=features.pop("vision_confidence"),
            confidence=features.pop("confidence"),
            text=text,
            extra_features=features,
        )
