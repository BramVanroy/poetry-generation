from poetry_gen.rhymer import Rhymer


def test_strict_rhymes_match_from_the_last_stressed_vowel():
    assert Rhymer.rhymes("older", "shoulder")
    assert not Rhymer.rhymes("gallery", "history")
    assert not Rhymer.rhymes("night", "night")


def test_rhyme_options_are_allowed_strict_rhymes():
    rhymer = Rhymer(allowed_words={"night", "light", "bright", "the", "rite"})

    assert rhymer.get_rhyme_options("night") == ["bright", "light", "rite"]
