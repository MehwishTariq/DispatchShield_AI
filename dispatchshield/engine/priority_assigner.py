"""Priority assignment using a strategy and safety guardrails."""

from typing import MutableMapping, Optional
from time import perf_counter

from dispatchshield.domain.results import PriorityPrediction
from dispatchshield.engine.shield_guardrail import ShieldGuardrail
from dispatchshield.engine.strategies.priority_strategy import PriorityStrategy
from dispatchshield.engine.strategies.xgboost_priority_model import (
    XGBoostPriorityModel,
)


class PriorityAssigner:
    """Predicts incident priority and validates its probability before returning."""

    # Use injected collaborators when supplied, otherwise use project defaults.
    def __init__(
        self,
        strategy: Optional[PriorityStrategy] = None,
        guardrail: Optional[ShieldGuardrail] = None,
    ) -> None:
        self._strategy = strategy if strategy is not None else XGBoostPriorityModel()
        self._guardrail = guardrail if guardrail is not None else ShieldGuardrail()

    # Predict priority, then apply guardrails to the resulting incident features.
    def assign(
        self,
        features: MutableMapping[str, object],
        *,
        timings: Optional[MutableMapping[str, float]] = None,
    ) -> PriorityPrediction:
        stage_started = perf_counter() if timings is not None else 0.0
        prediction = self._strategy.predict(features)
        if timings is not None:
            timings["priority_fusion_seconds"] = perf_counter() - stage_started
            stage_started = perf_counter()
        self._guardrail.verify(features, prediction.priority_probability)
        if timings is not None:
            timings["guardrail_seconds"] = perf_counter() - stage_started
        return prediction
