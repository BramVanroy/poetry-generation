import functools
import re
import string
from collections.abc import Collection
from dataclasses import dataclass

from Phyme import rhymeUtils

from poetry_gen.utils import WEAK_LINE_END_WORDS


@functools.cache
def cmu_rhyme_keys() -> tuple[dict[str, set[tuple[str, ...]]], dict[tuple[str, ...], set[str]]]:
    """Map each word of the CMU dictionary to its rhyme keys, and each rhyme key to its words. A rhyme key is the
    list of phonemes from the last stressed vowel to the end, without stress marks: ("OW", "L", "D", "ER") for
    "shoulder" and "older".

    Returns:
        The rhyme keys per lower-cased word and the lower-cased words per rhyme key.
    """
    word2keys: dict[str, set[tuple[str, ...]]] = {}
    key2words: dict[tuple[str, ...], set[str]] = {}
    for entry, phones in rhymeUtils.word_phone_dict.items():
        stressed = [idx for idx, phone in enumerate(phones) if phone[-1] in "12"]
        if stressed:
            word = re.sub(r"\(\d+\)$", "", entry).lower()
            key = tuple(phone.rstrip("012") for phone in phones[stressed[-1] :])
            word2keys.setdefault(word, set()).add(key)
            key2words.setdefault(key, set()).add(word)
    return word2keys, key2words


@dataclass
class Rhymer:
    """Finds rhyming words. `get_rhyme_options` and `rhymes` use strict rhymes from the CMU dictionary, and
    `allowed_words` (if given) limits the words that `get_rhyme_options` offers, e.g. to common words.
    """

    allowed_words: Collection[str] | None = None

    def __post_init__(self):
        if self.allowed_words is not None:
            self.allowed_words = frozenset(self.allowed_words)

    @staticmethod
    def last_word(line: str) -> str:
        """Get the last token of a line that has a letter, lower-cased and without punctuation around it. For
        example, "shown Here ." gives "here".
        """
        for token in reversed(line.split()):
            if any(char.isalpha() for char in token):
                return token.strip(string.punctuation).lower()
        return ""

    @staticmethod
    def rhymes(word: str, other: str) -> bool:
        """Check whether two different lower-cased words share a CMU rhyme key, e.g. "older" and "shoulder"."""
        word2keys = cmu_rhyme_keys()[0]
        return word != other and bool(word2keys.get(word, set()) & word2keys.get(other, set()))

    def get_rhyme_options(self, word: str) -> list[str]:
        """Get the words that may end a line that rhymes with a lower-cased word: its strict rhymes that are allowed,
        that consist of letters, that are no weak line end (such as "the") and that are longer than two letters
        (except a few words such as "me").

        Returns:
            The sorted options.
        """
        word2keys, key2words = cmu_rhyme_keys()
        options = set().union(*(key2words[key] for key in word2keys.get(word, set()))) - {word}
        return sorted(
            option
            for option in options
            if option.isalpha()
            and option not in WEAK_LINE_END_WORDS
            and (len(option) > 2 or option in {"be", "go", "it", "me", "oh", "up", "us"})
            and (self.allowed_words is None or option in self.allowed_words)
        )
