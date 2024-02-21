import pytest
from poetry_gen.rhymer import Rhymer


def test_rhymer_initialization_with_both_files():
    rhymer = Rhymer("farm2rhyme.pkl", "farm2rhyme_inv.pkl")
    assert rhymer.f_word2rhyme == "farm2rhyme.pkl"
    assert rhymer.f_rhyme2word == "farm2rhyme_inv.pkl"


def test_rhymer_initialization_with_no_files():
    rhymer = Rhymer()
    assert rhymer.f_word2rhyme is None
    assert rhymer.f_rhyme2word is None


def test_rhymer_initialization_with_one_file_raises_error():
    with pytest.raises(ValueError):
        Rhymer("farm2rhyme.pkl", None)
    with pytest.raises(ValueError):
        Rhymer(None, "farm2rhyme.pkl")


def test_get_farm_rhymes_no_custom():
    assert Rhymer().get_rhyming_words("farm") == [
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
    ]


def test_get_farm_rhymes_with_custom():
    assert Rhymer("farm2rhyme.pkl", "farm2rhyme_inv.pkl").get_rhyming_words("farm") == [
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
    ]
