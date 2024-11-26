import pytest

pytest.importorskip("kenlm")

from poetry_gen.ngram import DefaultModel


def test_get_property_file_with_valid_property():
    model = DefaultModel(
        model_repo="BramVanroy/kenlm_sonar",
        spacy_model="nl_core_news_sm",
        token="kenlm_sonar_token.arpa.bin",
        pos="kenlm_sonar_pos.arpa.bin",
        dep="kenlm_sonar_dep.arpa.bin",
        lemma="kenlm_sonar_lemma.arpa.bin",
    )
    assert model.get_property_file("token") == "kenlm_sonar_token.arpa.bin"


def test_get_property_file_with_invalid_property():
    model = DefaultModel(
        model_repo="BramVanroy/kenlm_sonar",
        spacy_model="nl_core_news_sm",
        token="kenlm_sonar_token.arpa.bin",
        pos="kenlm_sonar_pos.arpa.bin",
        dep="kenlm_sonar_dep.arpa.bin",
        lemma="kenlm_sonar_lemma.arpa.bin",
    )
    with pytest.raises(ValueError):
        model.get_property_file("invalid_property")
