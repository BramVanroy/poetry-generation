from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar


@dataclass
class Score:
    """Score class that contains the name of the metric, the value of the metric and whether higher is better."""

    name: str
    value: float | None
    higher_is_better: bool
    norm_value: float | None = None
    custom_name: str | None = field(default=None, kw_only=True)


@dataclass
class Metric(ABC):
    """Abstract class for metrics that can evaluate given lines of text.
    Must contain a `score` and `batch_score` method. Must specify its name, which return_key will be used for the Score
    and whether higher is better. If the metric requires past lines to be evaluated, it should specify so.
    """

    name: ClassVar[str]
    return_key: ClassVar[str]
    higher_is_better: ClassVar[bool]
    requires_past_lines: ClassVar[bool]
    requires_full_poem: ClassVar[bool] = False
    custom_name: str | None = field(default=None, kw_only=True)

    @abstractmethod
    def score(self, *args, **kwargs) -> Score:
        raise NotImplementedError

    @abstractmethod
    def batch_score(self, *args, **kwargs) -> list[Score]:
        raise NotImplementedError

    def add_score(self, value: Any) -> Score:
        """Create a Score object from a value."""
        return Score(name=self.name, value=value, higher_is_better=self.higher_is_better, custom_name=self.custom_name)
