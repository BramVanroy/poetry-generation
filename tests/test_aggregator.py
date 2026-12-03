import pytest

from poetry_gen.metrics import MeanAggregator
from poetry_gen.metrics.aggregator import SimpleAggregator
from poetry_gen.metrics.base import Score
from poetry_gen.metrics.normalizer import NORM_CLS


@pytest.mark.parametrize("mean_type", ["arithmetic", "geometric", "harmonic"])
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


def test_weight_applies_to_the_flipped_score():
    aggregator = MeanAggregator(use_norm_scores=True, mean_type="arithmetic", weights={"nll": 0.2})
    scores = NORM_CLS["minmax"]()([Score("nll", value, False) for value in (2.0, 4.0)])
    best, worst = (aggregator([score]) for score in scores)
    assert (best, worst) == (0.2, 0.0)


@pytest.mark.parametrize("higher_is_better", [True, False])
def test_missing_score_gets_the_fill_value(higher_is_better: bool):
    aggregator = MeanAggregator(use_norm_scores=True, mean_type="arithmetic", fillna=0.0)
    assert aggregator([Score("metric", None, higher_is_better)]) == 0.0


def test_remove_drops_missing_scores():
    aggregator = MeanAggregator(na_handling="remove", mean_type="arithmetic")
    assert aggregator([Score("rhyme", None, True), Score("syllables", 1.0, True)]) == 1.0


def test_unknown_na_handling_raises():
    with pytest.raises(ValueError, match="na_handling"):
        MeanAggregator(na_handling="ignore")([Score("rhyme", None, True)])


@pytest.mark.parametrize("norm", [None, "minmax", "rank", "zscore"])
@pytest.mark.parametrize("higher_is_better", [True, False])
@pytest.mark.parametrize("consider_higher_better", [True, False])
@pytest.mark.parametrize("aggregator_cls", [SimpleAggregator, MeanAggregator])
def test_result_follows_consider_higher_better(
    aggregator_cls: type[SimpleAggregator], consider_higher_better: bool, higher_is_better: bool, norm: str | None
):
    scores = [Score("metric", value, higher_is_better) for value in (0.2, 0.4)]
    if norm:
        NORM_CLS[norm]()(scores)
    aggregator = aggregator_cls(use_norm_scores=norm is not None, consider_higher_better=consider_higher_better)

    low, high = (aggregator([score]) for score in scores)

    assert (high > low) == (higher_is_better == consider_higher_better)


@pytest.mark.parametrize("norm", ["minmax", "rank", "zscore"])
@pytest.mark.parametrize("values", [[2.0], [2.0, 2.0, 2.0]])
def test_equal_scores_are_neutral_in_both_directions(norm: str, values: list[float]):
    neutral = 0.0 if norm == "zscore" else 0.5
    for higher_is_better in (True, False):
        scores = NORM_CLS[norm]()([Score("metric", value, higher_is_better) for value in values])
        assert [score.norm_value for score in scores] == [neutral] * len(values)


@pytest.mark.parametrize(
    ("higher_is_better", "expected"), [(True, [0.0, 0.5, 0.5, None, 1.0]), (False, [1.0, 0.5, 0.5, None, 0.0])]
)
def test_rank_gives_ties_the_same_value(higher_is_better: bool, expected: list[float | None]):
    scores = NORM_CLS["rank"]()([Score("metric", value, higher_is_better) for value in (1.0, 2.0, 2.0, None, 3.0)])
    assert [score.norm_value for score in scores] == expected


@pytest.mark.parametrize("mean_type", ["arithmetic", "geometric", "harmonic"])
@pytest.mark.parametrize("norm", ["minmax", "rank"])
@pytest.mark.parametrize("values", [[2.0], [2.0, 2.0], [1.0, 2.0, 3.0]])
def test_minmax_and_rank_work_with_all_means(values: list[float], norm: str, mean_type: str):
    aggregator = MeanAggregator(use_norm_scores=True, mean_type=mean_type)
    nll = NORM_CLS[norm]()([Score("nll", value, False) for value in values])
    rhyme = NORM_CLS[norm]()([Score("rhyme", None, True) for _ in values])

    results = [aggregator(list(pair)) for pair in zip(nll, rhyme, strict=True)]

    assert results == sorted(results, reverse=True)
    assert len(set(results)) == len(set(values))


@pytest.mark.parametrize("mean_type", ["geometric", "harmonic"])
@pytest.mark.parametrize("nll", [1.0, 4.0])
def test_means_reject_scores_of_minus_one_or_lower(nll: float, mean_type: str):
    with pytest.raises(ValueError, match=f"{mean_type} mean needs scores above -1"):
        MeanAggregator(mean_type=mean_type)([Score("nll", nll, False)])


def test_zscore_with_harmonic_mean_rejects_low_scores():
    scores = NORM_CLS["zscore"]()([Score("rhyme", value, True) for value in (1.0, 2.0, 3.0)])
    with pytest.raises(ValueError, match="needs scores above -1"):
        MeanAggregator(use_norm_scores=True, mean_type="harmonic")([scores[0]])
