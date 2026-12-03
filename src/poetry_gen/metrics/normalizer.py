from abc import ABC, abstractmethod
from bisect import bisect_left, bisect_right
from statistics import mean, stdev

from poetry_gen.metrics.base import Score


class Normalizer(ABC):
    """Base class that normalizes the scores of each metric across candidates. A higher `norm_value` is always better:
    if lower is better for the metric, the normalized score is flipped.
    """

    @abstractmethod
    def __call__(self, scores: list[Score]) -> list[Score]:
        """Normalize the scores per metric and store the result in `norm_value`.

        Args:
            scores: Scores of the candidates.

        Returns:
            The same scores, with `norm_value` filled in where `value` is not None.
        """
        raise NotImplementedError


def group_scores(scores: list[Score]) -> dict[str, list[Score]]:
    """Group scores by the custom name of the metric, or else by its name.

    Args:
        scores: The scores to group.

    Returns:
        The scores per metric.
    """
    metric_groups: dict[str, list[Score]] = {}
    for score in scores:
        key = score.custom_name if score.custom_name else score.name
        metric_groups.setdefault(key, []).append(score)
    return metric_groups


class MinMaxNormalizer(Normalizer):
    """Scales the scores of each metric to [0, 1] with (value - min) / (max - min). For example, 2, 3 and 6 become
    0.0, 0.25 and 1.0. If lower is better, x becomes 1 - x: 1.0, 0.75 and 0.0. If all values are equal, they become
    0.5.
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
                    s.norm_value = 0.5
                else:
                    norm_value = (s.value - min_v) / (max_v - min_v)
                    s.norm_value = norm_value if s.higher_is_better else 1.0 - norm_value
        return scores


class ZScoreNormalizer(Normalizer):
    """Scales the scores of each metric to mean 0 and standard deviation 1 with (value - mean) / std. For example,
    1, 2 and 3 become -1.0, 0.0 and 1.0. If lower is better, x becomes -x: 1.0, 0.0 and -1.0. If all values are equal,
    they become 0.0.
    """

    def __call__(self, scores: list[Score]) -> list[Score]:
        metric_groups = group_scores(scores)

        for group in metric_groups.values():
            values = [s.value for s in group if s.value is not None]
            if not values:
                continue

            m = mean(values)
            sd = stdev(values) if len(values) > 1 else 0.0

            for s in group:
                if s.value is None:
                    continue
                elif sd == 0.0:
                    s.norm_value = 0.0
                else:
                    norm_value = (s.value - m) / sd
                    s.norm_value = norm_value if s.higher_is_better else -norm_value
        return scores


class RankNormalizer(Normalizer):
    """Replaces the scores of each metric by rank / (n - 1), where rank 0 is the lowest of n values. Equal values get
    the mean of their ranks. For example, 2, 100 and 3 become 0.0, 1.0 and 0.5, and 1, 2, 2 and 3 become 0.0, 0.5, 0.5
    and 1.0. If lower is better, x becomes 1 - x. A single value becomes 0.5.
    """

    def __call__(self, scores: list[Score]) -> list[Score]:
        metric_groups = group_scores(scores)

        for group in metric_groups.values():
            values = sorted(s.value for s in group if s.value is not None)
            n = len(values)
            for s in group:
                if s.value is None:
                    continue
                mean_rank = (bisect_left(values, s.value) + bisect_right(values, s.value) - 1) / 2
                norm_value = mean_rank / (n - 1) if n > 1 else 0.5
                s.norm_value = norm_value if s.higher_is_better else 1.0 - norm_value

        return scores


NORM_CLS = {
    "minmax": MinMaxNormalizer,
    "zscore": ZScoreNormalizer,
    "rank": RankNormalizer,
}
