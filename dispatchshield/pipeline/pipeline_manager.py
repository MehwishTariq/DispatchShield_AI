"""Coordinates model inference, feature extraction, scoring, and reporting."""

from typing import Optional, Sequence

from dispatchshield.domain.results import BriefingReport, IncidentPayload
from dispatchshield.engine.details_extractor import DetailsExtractor
from dispatchshield.engine.priority_assigner import PriorityAssigner
from dispatchshield.models.base_audio_model import BaseAudioModel
from dispatchshield.models.base_nlp_model import BaseNLPModel
from dispatchshield.models.base_vision_model import BaseVisionModel
from dispatchshield.models.nlp.distilbert_nlp_model import (
    DistilBERTNERModel,
    TextSource,
)
from dispatchshield.reporting.report_generator import ReportGenerator


class PipelineManager:
    """Runs available modality models and produces a briefing report."""

    # Retain model and service dependencies used to process incident payloads.
    def __init__(
        self,
        audio_models: Sequence[BaseAudioModel] = (),
        vision_models: Sequence[BaseVisionModel] = (),
        nlp_models: Sequence[BaseNLPModel] = (),
        details_extractor: Optional[DetailsExtractor] = None,
        priority_assigner: Optional[PriorityAssigner] = None,
        report_generator: Optional[ReportGenerator] = None,
    ) -> None:
        self._audio_models = audio_models
        self._vision_models = vision_models
        self._nlp_models = nlp_models
        self._details_extractor = details_extractor or DetailsExtractor()
        self._priority_assigner = priority_assigner or PriorityAssigner()
        self._report_generator = report_generator or ReportGenerator()

    # Run available modality models, assign priority, and build the final report.
    def process(self, payload: IncidentPayload) -> BriefingReport:
        model_outputs: list[dict[str, object]] = []
        transcript: Optional[str] = None

        if payload.audio is not None:
            for model in self._audio_models:
                output = dict(model.process(payload.audio))
                model_outputs.append(output)
                transcript_value = output.get("transcript")
                if isinstance(transcript_value, str):
                    transcript = transcript_value
            if self._nlp_models:
                for model in self._audio_models:
                    model.release()

        if payload.image is not None:
            for model in self._vision_models:
                model_outputs.append(dict(model.process(payload.image)))

        if transcript is not None and (
            len(transcript.strip()) >= 2 or payload.text is None
        ):
            text = transcript
            text_source: TextSource = "transcript"
        else:
            text = payload.text
            text_source = "direct_text"
        if text is not None:
            for model in self._nlp_models:
                if isinstance(model, DistilBERTNERModel):
                    output = model.process_with_source(text, text_source)
                elif len(text.strip()) >= 2:
                    output = model.process(text)
                else:
                    continue
                model_outputs.append(dict(output))

        raw_features = self._details_extractor.extract(payload, model_outputs)
        features = raw_features.as_dict()
        priority_prediction = self._priority_assigner.assign(features)
        return self._report_generator.generate(features, priority_prediction)
