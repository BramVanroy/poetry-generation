from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field, replace
from statistics import geometric_mean, mean
from typing import Literal

from poetry_gen.metrics.base import Score


@dataclass
class Aggregator(ABC):
    """Aggregator class to combine multiple scores into a single score

    :param na_handling: how to handle None scores
    - remove: remove the score
    - replace: replace the score with the fillna parameter
    - raise: raise a ValueError
    :param fillna: value to replace None scores with if na_handling is set to 'replace'
    :param use_norm_scores: if True, use the normalized scores (norm_value) instead of the raw scores (value).
    :param weights: weights to apply to the scores. If None, all scores are treated equally.
    Should be a dictionary with the score name as key and the weight as value.
    """

    na_handling: Literal["remove", "replace", "raise"] = "replace"
    fillna: float = 0.0
    use_norm_scores: bool = False
    weights: dict[str, float] = field(default_factory=dict)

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
            val = score.norm_value if self.use_norm_scores else score.value
            if val is None:
                if self.na_handling == "raise":
                    raise ValueError(f"Score value is None: {score}")
                elif self.na_handling == "ignore":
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
                new_scores.append(score)

        if not new_scores:
            raise ValueError("All scores are None, which makes any form of aggregation impossible")

        return new_scores

    def weigh_scores(self, scores: list[Score]) -> list[Score]:
        """Apply weights to the scores. If no weights are provided, all scores are treated equally.

        :param scores: the original scores
        :return: the updated scores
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
    """Simple aggregator that sums all the scores.

    :param na_handling: how to handle None scores
    - remove: remove the score
    - replace: replace the score with the fillna parameter
    - raise: raise a ValueError
    :param fillna: value to replace None scores with if na_handling is set to 'replace'
    :param weights: weights to apply to the scores. If None, all scores are treated equally.
    Should be a dictionary with the score name as key and the weight as value.
    :param consider_higher_better: if True, the higher the score, the better. If False, the lower the score, the better.
    """

    consider_higher_better: bool = True

    def __call__(self, scores: list[Score], **kwargs):
        scores = self.process_none(scores)
        scores = self.weigh_scores(scores)
        final_score = 0
        for score in scores:
            val = score.norm_value if self.use_norm_scores else score.value
            if score.higher_is_better or not self.consider_higher_better:
                final_score += val
            else:
                final_score -= val
        return final_score


@dataclass
class MeanAggregator(SimpleAggregator):
    """Aggregator that calculates the mean of the scores, can be arithmetic, geometric or harmonic

    :param na_handling: how to handle None scores
    - remove: remove the score
    - replace: replace the score with the fillna parameter
    - raise: raise a ValueError
    :param fillna: value to replace None scores with if na_handling is set to 'replace'
    :param weights: weights to apply to the scores. If None, all scores are treated equally.
    Should be a dictionary with the score name as key and the weight as value.
    :param consider_higher_better: if True, the higher the score, the better. If False, the lower the score, the better.
    :param mean_type: the type of mean to calculate. Can be 'arithmetic', 'geometric' or 'harmonic'.
    - arithmetic: the arithmetic mean (i.e. the sum of the scores divided by the number of scores)
    - geometric: the geometric mean (i.e. the nth root of the product of the scores, where n is the number of scores)
    - harmonic: the harmonic mean (i.e. the number of scores divided by the sum of the reciprocals of the scores)
    """

    mean_type: Literal["arithmetic", "geometric", "harmonic"] = "harmonic"

    def __post_init__(self):
        if self.mean_type not in ["arithmetic", "geometric", "harmonic"]:
            raise ValueError(f"mean_type must be one of 'arithmetic', 'geometric', 'harmonic', got {self.mean_type}")

    def __call__(self, scores: list[Score]):
        """Calculate the mean of the scores, can be arithmetic, geometric or harmonic. If higher_is_better
        for a given score is False, and consider_higher_better is True, a raw score is multiplied by -1 and a
        normalized score x becomes 1 - x. With consider_higher_better, a higher output is therefore better.
        For example, a normalized NLL of 0.0 (the lowest NLL) counts as 1.0.

        :param scores: list of Score objects
        :return: the mean of the scores
        """
        if self.consider_higher_better and self.use_norm_scores:
            # Flip first, so that a missing score does not become the best one and weights scale the flipped score.
            # 1 - x keeps min-max and rank scores in [0, 1]. With -x, the harmonic mean could divide by zero.
            scores = [
                score
                if score.higher_is_better or score.norm_value is None
                else replace(score, norm_value=1.0 - score.norm_value)
                for score in scores
            ]
        scores = self.process_none(scores)
        scores = self.weigh_scores(scores)

        if self.consider_higher_better and not self.use_norm_scores:
            abs_scores = []
            for score in scores:
                val = score.value
                if val is None:
                    continue

                if score.higher_is_better:
                    abs_scores.append(val)
                else:
                    # Turn value negative so that the mean is calculated correctly
                    # by considering the lower value as better
                    # E.g., in the original score 1 would be better than 100
                    # so here we turn that into -1 vs -100 so that the mean
                    # always ends up with higher=better
                    abs_scores.append(-val)
        else:
            abs_scores = [score.norm_value if self.use_norm_scores else score.value for score in scores]

        if self.mean_type == "arithmetic":
            return mean(abs_scores)
        elif self.mean_type == "geometric":
            return geometric_mean(abs_scores)
        elif self.mean_type == "harmonic":
            # +1 to avoid division by zero - since harmonic mean will be used
            # for all lines/texts, there is no problem in adding 1 to all scores
            # because that will be consistent across all lines/texts
            abs_scores = [score + 1.0 for score in abs_scores]
            return len(abs_scores) / sum([1 / score for score in abs_scores])
