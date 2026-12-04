import math

import pytest

from poetry_gen.metrics import MetricCombinator, RhymeMetric
from poetry_gen.rhymer import Rhymer


@pytest.mark.parametrize(("line", "expected"), [("she raised the Alarm !", 1.0), ("down on the farm", 0.0)])
def test_later_line_scores_a_strict_rhyme_with_the_first_line_of_its_group(line: str, expected: float):
    assert RhymeMetric(rhymer=Rhymer(), rhyme_scheme="AA").score(line, ["Down on the farm."]).value == expected


@pytest.mark.parametrize(("line", "expected"), [("down on the farm", math.log(3)), ("she left the house", 0.0)])
def test_first_line_of_a_rhyme_group_scores_its_number_of_rhyme_options(line: str, expected: float):
    metric = RhymeMetric(rhymer=Rhymer(allowed_words={"alarm", "harm"}), rhyme_scheme="AA")

    assert [score.value for score in MetricCombinator([metric]).batch_score([line])[0]] == pytest.approx([expected])
