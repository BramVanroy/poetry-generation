from abc import ABC, abstractmethod
from statistics import mean, stdev

from poetry_gen.metrics.base import Score


class Normalizer(ABC):
    """Abstract base class for normalizing scores per metric across candidates."""

    @abstractmethod
    def __call__(self, scores: list[Score]) -> list[Score]:
        """Normalize a list of Score objects (per metric), storing the result in norm_value."""
        raise NotImplementedError


def group_scores(scores: list[Score]) -> dict[str, list[Score]]:
    """Group scores by metric name or custom name."""
    metric_groups: dict[str, list[Score]] = {}
    for score in scores:
        key = score.custom_name if score.custom_name else score.name
        metric_groups.setdefault(key, []).append(score)
    return metric_groups


class MinMaxNormalizer(Normalizer):
    """
    Normalizes scores per metric using min-max normalization (scales to [0, 1]).

    Intuition:
        - For each metric (e.g., syllable count, rhyme score), this normalizer finds the minimum and maximum score across all line candidates.
        - Each score is then scaled so that the lowest value becomes 0 and the highest becomes 1, with all others proportionally in between.
        - This ensures all metrics contribute equally to aggregation, regardless of their original scale.

    Math:
        norm_value = (value - min) / (max - min)
        where min and max are the minimum and maximum values for that metric across all candidates.
    """

    def __call__(self, scores: list[Score]) -> list[Score]:
        metric_groups = group_scores(scores)

        for group in metric_groups.values():
            values = [s.value for s in group if s.value is not None]
            if not values:
                continue
            min_v = min(values)
            max_v = max(values)
            for s in group:
                if s.value is None:
                    continue
                elif max_v == min_v:
                    s.norm_value = 1.0  # or 0.0, but 1.0 means all are equal
                else:
                    s.norm_value = (s.value - min_v) / (max_v - min_v)
        return scores


class ZScoreNormalizer(Normalizer):
    """
    Normalizes scores per metric using z-score normalization (mean=0, std=1).

    Intuition:
        - For each metric, this normalizer centers the scores around 0 and scales them by their standard deviation.
        - A normalized score tells you how many standard deviations a candidate is from the mean for that metric.
        - Useful when you want to compare how 'unusual' a candidate's score is relative to others, regardless of the metric's original range.

    Math:
        norm_value = (value - mean) / std
        where mean and std are the mean and standard deviation for that metric across all candidates.
    """

    def __call__(self, scores: list[Score]) -> list[Score]:
        metric_groups = group_scores(scores)

        for group in metric_groups.values():
            values = [s.value for s in group if s.value is not None]
            if not values:
                continue

            m = mean(values)
            if len(values) > 1:
                sd = stdev(values)
            else:
                sd = 0.0

            for s in group:
                if s.value is None:
                    continue
                elif sd == 0.0:
                    s.norm_value = 0.0
                else:
                    s.norm_value = (s.value - m) / sd
        return scores


class RankNormalizer(Normalizer):
    """
    Normalizes scores per metric by ranking (scales to [0, 1] by rank).

    Intuition:
        - For each metric, this normalizer sorts all candidates by their score and assigns a normalized value based on their rank.
        - The lowest score gets 0, the highest gets 1, and others are evenly spaced in between (ranked).
        - This is robust to outliers and ignores the actual magnitude of differences, focusing only on the order of candidates.
        - Useful when you care about which candidate is best/worst for a metric, not by how much.

    Math:
        norm_value = rank / (n - 1)
        where rank is the position in the sorted list (starting from 0), and n is the number of valid scores for that metric.
    """

    def __call__(self, scores: list[Score]) -> list[Score]:
        metric_groups = group_scores(scores)

        for group in metric_groups.values():
            # Get valid scores and their indices
            valid_scores = [(idx, s.value) for idx, s in enumerate(group) if s.value is not None]
            if not valid_scores:
                continue
            # Sort by score value
            sorted_scores = sorted(valid_scores, key=lambda x: x[1])
            n = len(sorted_scores)
            # Assign ranks by index in sorted order
            for rank, (idx, _) in enumerate(sorted_scores):
                group[idx].norm_value = rank / (n - 1) if n > 1 else 1.0

        return scores


NORM_CLS = {
    "minmax": MinMaxNormalizer,
    "zscore": ZScoreNormalizer,
    "rank": RankNormalizer,
}
