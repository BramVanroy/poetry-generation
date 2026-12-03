from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from statistics import geometric_mean, harmonic_mean, mean
from typing import Literal

from poetry_gen.metrics.base import Score


@dataclass
class Aggregator(ABC):
    """Base class that combines multiple scores into a single score.

    Args:
        na_handling: How to handle None scores: "remove" drops the score, "replace" uses `fillna` and "raise"
            raises a ValueError.
        fillna: Value that replaces None scores if `na_handling` is "replace".
        use_norm_scores: Whether to use the normalized scores (`norm_value`) instead of the raw scores (`value`).
        weights: Weight per metric, with the custom name (or else the name) of the metric as key. Metrics that are
            not in the dictionary have weight 1.0.
    """

    na_handling: Literal["remove", "replace", "raise"] = "replace"
    fillna: float = 0.0
    use_norm_scores: bool = False
    weights: dict[str, float] = field(default_factory=dict)

    @abstractmethod
    def __call__(self, scores: list[Score], **kwargs) -> float:
        raise NotImplementedError

    def process_none(self, scores: list[Score]) -> list[Score]:
        """Handle None scores according to `na_handling`. With "remove", the number of scores can differ between
        candidates, which biases the comparison.

        Args:
            scores: The original scores.

        Returns:
            The updated scores.

        Raises:
            ValueError: If a score is None and `na_handling` is "raise" or unknown, or if no scores are left.
        """
        new_scores = []
        for score in scores:
            val = score.norm_value if self.use_norm_scores else score.value
            if val is None:
                if self.na_handling == "raise":
                    raise ValueError(f"Score value is None: {score}")
                elif self.na_handling == "remove":
                    continue
                elif self.na_handling == "replace":
                    score_props = asdict(score)
                    if self.use_norm_scores:
                        score_props["norm_value"] = self.fillna
                    else:
                        score_props["value"] = self.fillna
                    new_score = Score(**score_props)
                    new_scores.append(new_score)
                else:
                    raise ValueError(f"na_handling must be 'remove', 'replace' or 'raise', got {self.na_handling!r}")
            else:
                new_scores.append(score)

        if not new_scores:
            raise ValueError("All scores are None, which makes any form of aggregation impossible")

        return new_scores

    def weigh_scores(self, scores: list[Score]) -> list[Score]:
        """Multiply each score with its weight. Scores without a weight do not change.

        Args:
            scores: The original scores.

        Returns:
            The weighted scores.
        """
        new_scores = []
        for score in scores:
            name = score.custom_name if score.custom_name else score.name
            weight = self.weights.get(name, 1.0)  # Changed: Get weight, default to 1.0 if not found
            score_props = asdict(score)
            if self.use_norm_scores:
                if score_props["norm_value"] is not None:
                    score_props["norm_value"] *= weight
            else:
                if score_props["value"] is not None:
                    score_props["value"] *= weight
            new_score = Score(**score_props)
            new_scores.append(new_score)

        return new_scores


@dataclass
class SimpleAggregator(Aggregator):
    """Aggregator that sums the scores.

    Args:
        na_handling: How to handle None scores: "remove" drops the score, "replace" uses `fillna` and "raise"
            raises a ValueError.
        fillna: Value that replaces None scores if `na_handling` is "replace".
        use_norm_scores: Whether to use the normalized scores (`norm_value`) instead of the raw scores (`value`).
        weights: Weight per metric, with the custom name (or else the name) of the metric as key. Metrics that are
            not in the dictionary have weight 1.0.
        consider_higher_better: Whether a higher result is better. If False, a lower result is better.
    """

    consider_higher_better: bool = True

    def get_values(self, scores: list[Score]) -> list[float]:
        """Fill or drop None scores, apply the weights and return the values in one direction. A raw score x becomes -x
        if its direction differs from `consider_higher_better`. Normalized scores do not change, because a higher
        `norm_value` is always better.

        Args:
            scores: Scores of one text, one per metric.

        Returns:
            The values to combine.
        """
        scores = self.weigh_scores(self.process_none(scores))
        if self.use_norm_scores:
            return [score.norm_value for score in scores]
        return [
            score.value if score.higher_is_better == self.consider_higher_better else -score.value for score in scores
        ]

    def orient_result(self, result: float) -> float:
        """Negate a result of normalized scores if a lower result is better.

        Args:
            result: The combined scores.

        Returns:
            The result in the direction of `consider_higher_better`.
        """
        return -result if self.use_norm_scores and not self.consider_higher_better else result

    def __call__(self, scores: list[Score], **kwargs):
        return self.orient_result(sum(self.get_values(scores)))


@dataclass
class MeanAggregator(SimpleAggregator):
    """Aggregator that calculates the mean of the scores.

    Args:
        na_handling: How to handle None scores: "remove" drops the score, "replace" uses `fillna` and "raise"
            raises a ValueError.
        fillna: Value that replaces None scores if `na_handling` is "replace".
        use_norm_scores: Whether to use the normalized scores (`norm_value`) instead of the raw scores (`value`).
        weights: Weight per metric, with the custom name (or else the name) of the metric as key. Metrics that are
            not in the dictionary have weight 1.0.
        consider_higher_better: Whether a higher result is better. If False, a lower result is better.
        mean_type: "arithmetic", "geometric" or "harmonic". The geometric and harmonic mean add 1 to each score
            first, so that a score of 0 does not decide the whole result.
    """

    mean_type: Literal["arithmetic", "geometric", "harmonic"] = "harmonic"

    def __post_init__(self):
        if self.mean_type not in ["arithmetic", "geometric", "harmonic"]:
            raise ValueError(f"mean_type must be one of 'arithmetic', 'geometric', 'harmonic', got {self.mean_type}")

    def __call__(self, scores: list[Score]):
        """Calculate the mean of the scores. The geometric and harmonic mean add 1 to each score first. For example, the
        geometric mean of 0.0 and 1.0 is sqrt(1 * 2).

        Args:
            scores: Scores of one text, one per metric.

        Returns:
            mean_score (float): The mean of the scores.

        Raises:
            ValueError: If `mean_type` is "geometric" or "harmonic" and a score is -1 or lower after weighting and
                flipping.
        """
        values = self.get_values(scores)

        if self.mean_type == "arithmetic":
            result = mean(values)
        else:
            if min(values) <= -1.0:
                raise ValueError(
                    f"The {self.mean_type} mean needs scores above -1, got {min(values)}. Use the 'arithmetic' mean, or"
                    " min-max or rank normalization."
                )
            mean_func = geometric_mean if self.mean_type == "geometric" else harmonic_mean
            result = mean_func([value + 1.0 for value in values])
        return self.orient_result(result)
