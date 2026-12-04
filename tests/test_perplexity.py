import math
from types import SimpleNamespace

import pytest
import torch
from transformers import BatchEncoding

from poetry_gen.metrics import MeanAggregator
from poetry_gen.metrics.normalizer import ZScoreNormalizer
from poetry_gen.metrics.perplexity import LineNLLMetric, LinePPLMetric, PoemNLLMetric, PoemPPLMetric


class FakeModel:
    """Gives token 1 a probability of 1/2 and token 2 a probability of 1/4 at each position."""

    device = "cpu"

    def __call__(self, input_ids: torch.Tensor, labels: torch.Tensor) -> SimpleNamespace:
        probs = torch.tensor([0.25, 0.5, 0.25])
        return SimpleNamespace(logits=probs.log().expand(*input_ids.shape, 3))


class FakeTokenizer:
    pad_token_id = 0

    def __call__(self, texts: list[str], **kwargs) -> BatchEncoding:
        return BatchEncoding({"input_ids": torch.tensor([[int(token) for token in text.split()] for text in texts])})


@pytest.mark.parametrize(
    ("metric_cls", "expected"),
    [
        (LineNLLMetric, [math.log(2), math.log(4)]),
        (PoemNLLMetric, [math.log(2), math.log(4)]),
        (LinePPLMetric, [2.0, 4.0]),
        (PoemPPLMetric, [2.0, 4.0]),
    ],
)
def test_scores_are_floats_that_can_be_normalized_and_averaged(metric_cls: type[LineNLLMetric], expected: list[float]):
    scores = metric_cls(model=FakeModel(), tokenizer=FakeTokenizer()).batch_score(["1 1 1", "2 2 2"])

    assert all(type(score.value) is float for score in scores)
    assert [score.value for score in scores] == pytest.approx(expected)
    assert all(score.norm_value is not None for score in ZScoreNormalizer()(scores))
    assert MeanAggregator(mean_type="arithmetic")([scores[0]]) == pytest.approx(-expected[0])


def test_last_word_only_scores_the_surprisal_of_the_last_word():
    metric = PoemNLLMetric(model=FakeModel(), tokenizer=FakeTokenizer(), last_word_only=True)

    assert [score.value for score in metric.batch_score(["1 1 2", "2 2 1"])] == pytest.approx(
        [math.log(4), math.log(2)]
    )
