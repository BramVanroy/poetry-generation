import pickle
from pathlib import Path

import pytest

from poetry_gen.rhymer import Rhymer


def test_rhymer_initialization_with_both_files():
    p_curr_dir = Path(__file__).resolve().parent
    pf_word2rhyme = p_curr_dir / "farm2rhyme.pkl"
    pf_rhyme2word = p_curr_dir / "farm2rhyme_inv.pkl"

    rhymer = Rhymer(pf_word2rhyme, pf_rhyme2word)
    assert rhymer.f_word2rhyme == pf_word2rhyme
    assert rhymer.f_rhyme2word == pf_rhyme2word

    # Verify pickle
    real_custom_word2rhyme = pickle.loads(pf_word2rhyme.read_bytes())
    real_custom_rhyme2words = pickle.loads(pf_rhyme2word.read_bytes())
    assert rhymer.custom_word2rhyme == real_custom_word2rhyme
    assert rhymer.custom_rhyme2words == real_custom_rhyme2words


def test_rhymer_initialization_with_no_files():
    rhymer = Rhymer()
    assert rhymer.f_word2rhyme is None
    assert rhymer.f_rhyme2word is None


def test_rhymer_initialization_with_one_file_raises_error():
    p_curr_dir = Path(__file__).resolve().parent
    pf_word2rhyme = p_curr_dir / "farm2rhyme.pkl"
    pf_rhyme2word = p_curr_dir / "farm2rhyme_inv.pkl"

    with pytest.raises(ValueError):
        Rhymer(pf_word2rhyme, None)
    with pytest.raises(ValueError):
        Rhymer(None, pf_rhyme2word)


def test_get_farm_rhymes_no_custom():
    assert set(Rhymer().get_rhyming_words("farm")) == {
        "alarm",
        "arm",
        "charm",
        "disarm",
        "ducharme",
        "farm",
        "forearm",
        "harm",
        "non-farm",
        "nonfarm",
        "rearm",
        "sharm",
        "unarm",
        "underarm",
    }


def test_get_farm_rhymes_with_custom():
    p_curr_dir = Path(__file__).resolve().parent
    pf_word2rhyme = p_curr_dir / "farm2rhyme.pkl"
    pf_rhyme2word = p_curr_dir / "farm2rhyme_inv.pkl"

    assert set(Rhymer(pf_word2rhyme, pf_rhyme2word).get_rhyming_words("farm")) == {
        "alarm",
        "arm",
        "calm",
        "charm",
        "disarm",
        "ducharme",
        "farm",
        "forearm",
        "harm",
        "madame",
        "non-farm",
        "nonfarm",
        "palm",
        "prom",
        "rearm",
        "sharm",
        "unarm",
        "underarm",
    }


def test_get_rhyming_words_does_not_change_custom_data():
    rhymer = Rhymer()
    rhymer.custom_word2rhyme = {"farm": ("arm",)}
    rhymer.custom_rhyme2words = {"arm": ["madame"]}

    first = rhymer.get_rhyming_words("farm")

    assert rhymer.custom_word2rhyme == {"farm": ("arm",)}
    assert rhymer.custom_rhyme2words == {"arm": ["madame"]}
    assert rhymer.get_rhyming_words("farm") == first


def test_strict_rhymes_match_from_the_last_stressed_vowel():
    assert Rhymer.rhymes("older", "shoulder")
    assert not Rhymer.rhymes("gallery", "history")
    assert not Rhymer.rhymes("night", "night")


def test_rhyme_options_are_allowed_strict_rhymes():
    rhymer = Rhymer(allowed_words={"night", "light", "bright", "the", "rite"})

    assert rhymer.get_rhyme_options("night") == ["bright", "light", "rite"]
