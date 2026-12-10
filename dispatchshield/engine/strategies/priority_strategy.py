"""Priority scoring strategy interface."""

from typing import Mapping, Protocol

from dispatchshield.domain.results import PriorityPrediction


class PriorityStrategy(Protocol):
    """Interface for strategies that predict incident priority."""

    # Return the predicted priority tier and its probability.
    def predict(self, features: Mapping[str, object]) -> PriorityPrediction:
        """Return the predicted tier and its normalized score."""
