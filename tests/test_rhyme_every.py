import pytest

from poetry_gen.poet import Poet
from poetry_gen.rhymer import Rhymer


def test_rhyme_every_type():
    rhymer = Rhymer()
    # Test cases that should pass
    Poet("gpt2", rhymer, rhyme_every=7, rhyme_scheme="ABA")
    Poet("gpt2", rhymer, rhyme_every=[7, 5, 7], rhyme_scheme="ABA")

    with pytest.raises(ValueError):
        Poet("gpt2", rhymer, rhyme_every=[7], rhyme_scheme="ABA")
