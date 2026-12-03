"""DistilBERT named-entity recognition model adapter."""

from typing import Callable, Mapping

from dispatchshield.models.base_nlp_model import BaseNLPModel, ModelOutput


class DistilBERTNERModel(BaseNLPModel):
    """NLP model backed by a configured DistilBERT NER predictor."""

    def __init__(
        self,
        predictor: Callable[[str], Mapping[str, object]],
    ) -> None:
        self._predictor = predictor

    def process(self, text: str) -> ModelOutput:
        return self._predictor(text)
