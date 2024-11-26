from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar


@dataclass
class Score:
    name: str
    value: float | None
    higher_is_better: bool


@dataclass
class Metric(ABC):
    name: ClassVar[str]
    return_key: ClassVar[str]
    higher_is_better: ClassVar[bool]

    @abstractmethod
    def score(self, *args, **kwargs) -> Score:
        raise NotImplementedError

    @abstractmethod
    def batch_score(self, *args, **kwargs) -> list[Score]:
        raise NotImplementedError
