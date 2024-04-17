import numpy as np
import pytest
from poetry_gen.linescore import LineScore


def test_linescore_initialization():
    linescore = LineScore(0.5, 0.5, 0.5, 0.5)
    assert linescore.rhyme_score == 0.5
    assert linescore.syllable_score == 0.5
    assert linescore.ppl_poem == 0.5
    assert linescore.ppl_line == 0.5

    assert linescore.norm_rhyme_score is None
    assert linescore.norm_syllable_score is None
    assert linescore.norm_ppl_poem is None
    assert linescore.norm_ppl_line is None


def test_linescore_initialization_with_invalid_values_raises_error():
    with pytest.raises(ValueError):
        LineScore(-1, 0.5, 0.5, 0.5)


def test_linescore_norm_and_score__and_sort():
    linescores = [("line1", LineScore(0.5, 0.5, 24.3, 35.3)), ("line2", LineScore(0.6, 0.6, 25.4, 33.3))]
    normed_linescores = LineScore.norm_score_sort(linescores)

    assert normed_linescores[0][0] == "line2"

    assert np.isclose([normed_linescores[0][1].score], [1.3333333333333333e-20])
    assert normed_linescores[0][1].norm_rhyme_score == 1.0
    assert normed_linescores[0][1].norm_syllable_score == 1.0
    assert normed_linescores[0][1].norm_ppl_poem == 1.0
    assert normed_linescores[0][1].norm_ppl_line == 0.0

    assert np.isclose([normed_linescores[1][1].score], [4e-20])
    assert normed_linescores[1][1].norm_rhyme_score == 0.0
    assert normed_linescores[1][1].norm_syllable_score == 0.0
    assert normed_linescores[1][1].norm_ppl_poem == 0.0
    assert normed_linescores[1][1].norm_ppl_line == 1.0
