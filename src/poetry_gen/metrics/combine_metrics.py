from poetry_gen.metrics.aggregator import Aggregator
from poetry_gen.metrics.base import Metric, Score
from poetry_gen.metrics.normalizer import Normalizer


class MetricCombinator:
    def __init__(
        self,
        metrics: list[Metric],
        score_aggregator: Aggregator | None = None,
        score_normalizer: dict[str, Normalizer] | Normalizer | None = None,
    ):
        self.metrics: list[Metric] = metrics
        self.score_aggregator: Aggregator | None = score_aggregator
        self.score_normalizer: dict[str, Normalizer] | Normalizer | None = score_normalizer

    def score(self, line: str, past_lines: list[str] | None = None) -> list[Score] | float:
        """Score a single text using the metrics in the combinator.

        Args:
            line: A given text.
            past_lines: Optional past lines in the poem.

        Returns:
            Either a list of Score items (one for each metric), or a single float score if an aggregator is provided.
        """
        return self.batch_score([line], past_lines=past_lines)[0]

    def batch_score(
        self,
        lines: list[str],
        past_lines: list[str] | None = None,
        aggregate: bool = True,
    ) -> list[list[Score]] | list[float]:
        """Score a batch of texts using the metrics in the combinator.

        Args:
            lines: A list of lines.
            past_lines: Optional past lines in the poem.
            aggregate: Whether to combine the scores of each text with the aggregator, if there is one.

        Returns:
            Either a list (one for each text) of lists of Score items (one for each metric), or a list of float
            scores if an aggregator is provided (one for each text).

        Raises:
            KeyError: If `score_normalizer` is a dict that lacks an entry for one of the metrics.
            TypeError: If `score_normalizer` is neither a Normalizer nor a dict.
        """
        if past_lines:
            poem_so_far = "\n".join(past_lines)
            poem_candidates = [f"{poem_so_far}\n{line}" for line in lines]
        else:
            poem_candidates = []

        # One list per line, each containing the scores for that line.
        scores = [[] for _ in range(len(lines))]
        for metric in self.metrics:
            if metric.requires_past_lines:
                # A metric that cannot score the first line of the poem returns None.
                metric_scores = metric.batch_score(lines, past_lines or [])
                if metric_scores is None:
                    continue
            elif metric.requires_full_poem:
                if not poem_candidates:
                    continue
                else:
                    metric_scores = metric.batch_score(poem_candidates)
            else:
                metric_scores = metric.batch_score(lines)

            for text_idx, score in enumerate(metric_scores):
                scores[text_idx].append(score)

        if self.score_normalizer:
            norm_scores = [[] for _ in range(len(lines))]
            # Can't use len(self.metrics) here because some metrics may not return scores and are "continue'd"
            # so we need to use the first line's scores to determine the currently applied metrics.
            for metric_idx, first_line_metric in enumerate(scores[0]):
                metric_name = (
                    first_line_metric.custom_name if first_line_metric.custom_name else first_line_metric.name
                )
                if isinstance(self.score_normalizer, Normalizer):
                    normalizer = self.score_normalizer
                elif isinstance(self.score_normalizer, dict):
                    try:
                        normalizer = self.score_normalizer[metric_name]
                    except KeyError as err:
                        raise KeyError(
                            f"Normalizer for metric '{metric_name}' not found in the provided normalizers."
                        ) from err
                else:
                    raise TypeError("score_normalizer must be a Normalizer instance or a dictionary of Normalizers.")

                # Group scores by metric and normalize them using the same normalizer
                group = [scores[line_idx][metric_idx] for line_idx in range(len(lines))]
                norm_group = normalizer(group)
                # Re-assign normalized scores back to the corresponding line (list of lists of scores).
                for line_idx in range(len(lines)):
                    norm_scores[line_idx].append(norm_group[line_idx])
            scores = norm_scores

        if self.score_aggregator is None or not aggregate:
            return scores
        else:
            # Aggregate the scores for each text using the provided aggregator.
            return [self.score_aggregator(text_scores) for text_scores in scores]
