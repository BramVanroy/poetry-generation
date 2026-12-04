import pytest

from poetry_gen.metrics import RhymeMetric
from poetry_gen.rhymer import Rhymer


@pytest.mark.parametrize(("line", "expected"), [("she raised the Alarm !", 1.0), ("down on the farm", 0.0)])
def test_later_line_scores_a_strict_rhyme_with_the_first_line_of_its_group(line: str, expected: float):
    assert RhymeMetric(rhymer=Rhymer(), rhyme_scheme="AA").score(line, ["Down on the farm."]).value == expected
