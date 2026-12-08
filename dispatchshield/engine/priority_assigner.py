"""Priority assignment using a strategy and safety guardrails."""

from typing import MutableMapping, Optional

from dispatchshield.engine.shield_guardrail import ShieldGuardrail
from dispatchshield.engine.strategies.emergency_math_model import EmergencyMathModel
from dispatchshield.engine.strategies.priority_strategy import PriorityStrategy


class PriorityAssigner:
    """Calculates a priority score and validates it before returning."""

    def __init__(
        self,
        strategy: Optional[PriorityStrategy] = None,
        guardrail: Optional[ShieldGuardrail] = None,
    ) -> None:
        self._strategy = strategy if strategy is not None else EmergencyMathModel()
        self._guardrail = guardrail if guardrail is not None else ShieldGuardrail()

    def assign(self, features: MutableMapping[str, object]) -> float:
        score = self._strategy.score(features)
        self._guardrail.verify(features, score)
        return score
