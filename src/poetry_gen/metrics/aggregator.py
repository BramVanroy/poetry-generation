from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from statistics import geometric_mean, harmonic_mean, mean
from typing import Literal

from poetry_gen.metrics.base import Score


@dataclass
class Aggregator(ABC):
    """Aggregator class to combine multiple scores into a single score"""

    na_handling: Literal["remove", "replace", "raise"] = "remove"
    fillna: float = 0.0

    @abstractmethod
    def __call__(self, scores: list[Score], **kwargs) -> float:
        raise NotImplementedError

    def process_none(self, scores: list[Score]) -> list[Score]:
        """Process None scores according to the na_handling parameter:
        - remove: remove the score
        - replace: replace the score with the fillna parameter
        - raise: raise a ValueError

        Note that 'remove' will make comparisons between different scores difficult, as the number of scores may vary.
        In aggregation, that will bias those with a None result.

        :param scores: the original scores
        :return: the update scores
        """
        new_scores = []
        for score in scores:
            if score.value is None:
                if self.na_handling == "raise":
                    raise ValueError(f"Score value is None: {score}")
                elif self.na_handling == "ignore":
                    continue
                elif self.na_handling == "replace":
                    new_score = Score(**asdict(score), value=self.fillna)
                    new_scores.append(new_score)
            else:
                new_scores.append(score)

        if not new_scores:
            raise ValueError("All scores are None, which makes any form of aggregation impossible")

        return new_scores


@dataclass
class SimpleAggregator(Aggregator):
    """Simple aggregator that sums all the scores. By default accounting for 'higher_is_better'"""

    consider_higher_better: bool = True

    def __call__(self, scores: list[Score], **kwargs):
        scores = self.process_none(scores)
        final_score = 0
        for score in scores:
            if score.higher_is_better or not self.consider_higher_better:
                final_score += score.value
            else:
                final_score -= score.value
        return final_score


@dataclass
class MeanAggregator(SimpleAggregator):
    """Aggregator that calculates the mean of the scores, can be arithmetic, geometric or harmonic"""

    mean_type: Literal["arithmetic", "geometric", "harmonic"] = "geometric"

    def __post_init__(self):
        if self.mean_type not in ["arithmetic", "geometric", "harmonic"]:
            raise ValueError(f"mean_type must be one of 'arithmetic', 'geometric', 'harmonic', got {self.mean_type}")

    def __call__(self, scores: list[Score], **kwargs):
        scores = self.process_none(scores)
        if self.consider_higher_better:
            abs_scores = []
            for score in scores:
                if score.higher_is_better:
                    abs_scores.append(score.value)
                else:
                    abs_scores.append(-score.value)
        else:
            abs_scores = scores

        if self.mean_type == "arithmetic":
            return mean(abs_scores)
        elif self.mean_type == "geometric":
            return geometric_mean(abs_scores)
        elif self.mean_type == "harmonic":
            return harmonic_mean(abs_scores)
