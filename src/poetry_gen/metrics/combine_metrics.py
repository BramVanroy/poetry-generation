from poetry_gen.metrics.aggregator import Aggregator
from poetry_gen.metrics.base import Metric, Score


class MetricCombinator:
    def __init__(self, metrics: list[Metric], score_aggregator: Aggregator | None = None):
        self.metrics: list[Metric] = metrics
        self.score_aggregator: Aggregator | None = score_aggregator

    def score(self, text: str, past_lines: None | list[str] = None) -> list[Score] | float:
        """Score a single text using the metrics in the combinator.
        :param text: a given text (e.g. a line or poem)
        :param past_lines: optional past lines in the poem
        :return: either a list of Score items (one for each metric), or a single float score if an aggregator is provided
        """
        scores = []

        for metric in self.metrics:
            if metric.requires_past_lines:
                score = metric.score(text, past_lines)
            else:
                score = metric.score(text)
            scores.append(score)

        return scores if self.score_aggregator is None else self.score_aggregator(scores)

    def batch_score(
        self,
        texts: list[str],
        past_lines: None | list[str] = None,
    ) -> list[list[Score]] | list[float]:
        """Score a batch of texts using the metrics in the combinator.
        :param texts: a list of texts (e.g. lines or poems)
        :param past_lines: optional past lines in the poem
        :return: either a list (one for each text) of lists of Score items (one for each metric), or a list of float
         scores if an aggregator is provided (one for each text)
        """
        scores = [[] for _ in range(len(texts))]

        for metric in self.metrics:
            if metric.requires_past_lines:
                if past_lines:
                    metric_scores = metric.batch_score(texts, past_lines)
                else:
                    continue
            else:
                metric_scores = metric.batch_score(texts)

            for text_idx, score in enumerate(metric_scores):
                scores[text_idx].append(score)

        return (
            scores if self.score_aggregator is None else [self.score_aggregator(text_scores) for text_scores in scores]
        )
