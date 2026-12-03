"""Priority scoring strategy interface."""

from typing import Mapping, Protocol


class PriorityStrategy(Protocol):
    """Interface for strategies that score extracted incident features."""

    def score(self, features: Mapping[str, object]) -> float:
        """Return a normalized priority score between zero and one."""
