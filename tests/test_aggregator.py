import pytest

from poetry_gen.metrics import MeanAggregator
from poetry_gen.metrics.base import Score
from poetry_gen.metrics.normalizer import NORM_CLS


@pytest.mark.parametrize("mean_type", ["arithmetic", "harmonic"])
@pytest.mark.parametrize("norm", ["minmax", "rank", "zscore"])
def test_low_nll_ranks_best_with_normalized_scores(norm: str, mean_type: str):
    scores = [Score("nll", value, higher_is_better=False) for value in (4.0, 2.0)]
    scores = NORM_CLS[norm]()(scores)
    aggregator = MeanAggregator(use_norm_scores=True, mean_type=mean_type)

    bad, good = (aggregator([score]) for score in scores)

    assert good > bad


def test_high_score_still_ranks_best_for_higher_is_better_metrics():
    aggregator = MeanAggregator(use_norm_scores=True, mean_type="arithmetic")
    assert aggregator([Score("rhyme", 1.0, True, norm_value=1.0)]) == 1.0
    assert aggregator([Score("rhyme", 0.0, True, norm_value=0.0)]) == 0.0


def test_weight_applies_after_the_direction_is_flipped():
    aggregator = MeanAggregator(use_norm_scores=True, mean_type="arithmetic", weights={"nll": 0.2})
    best, worst = (aggregator([Score("nll", 2.0, False, norm_value=norm)]) for norm in (0.0, 1.0))
    assert (best, worst) == (0.2, 0.0)


@pytest.mark.parametrize("higher_is_better", [True, False])
def test_missing_score_gets_the_fill_value(higher_is_better: bool):
    aggregator = MeanAggregator(use_norm_scores=True, mean_type="arithmetic", fillna=0.0)
    assert aggregator([Score("metric", None, higher_is_better)]) == 0.0


def test_no_flip_when_lower_is_considered_better():
    aggregator = MeanAggregator(use_norm_scores=True, mean_type="arithmetic", consider_higher_better=False)
    assert aggregator([Score("nll", 4.0, False, norm_value=1.0)]) == 1.0


def test_remove_drops_missing_scores():
    aggregator = MeanAggregator(na_handling="remove", mean_type="arithmetic")
    assert aggregator([Score("rhyme", None, True), Score("syllables", 1.0, True)]) == 1.0


def test_unknown_na_handling_raises():
    with pytest.raises(ValueError, match="na_handling"):
        MeanAggregator(na_handling="ignore")([Score("rhyme", None, True)])
