import contextlib
import functools
import pickle
import re
import string
from collections.abc import Collection
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import Literal

from Phyme import Phyme, rhymeUtils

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

    f_word2rhyme: str | PathLike | None = None
    f_rhyme2word: str | PathLike | None = None
    allowed_words: Collection[str] | None = None
    custom_word2rhyme: dict[str, tuple[str, ...]] = field(init=False, default_factory=dict)
    custom_rhyme2words: dict[str, list[str]] = field(init=False, default_factory=dict)

    def __post_init__(self):
        if self.allowed_words is not None:
            self.allowed_words = frozenset(self.allowed_words)
        if (self.f_rhyme2word and not self.f_word2rhyme) or (self.f_word2rhyme and not self.f_rhyme2word):
            raise ValueError("Either both or neither f_word2rhyme and f_rhyme2word must be provided.")

        # TODO: allow JSON files
        self.custom_word2rhyme = pickle.loads(Path(self.f_word2rhyme).read_bytes()) if self.f_word2rhyme else {}
        self.custom_rhyme2words = pickle.loads(Path(self.f_rhyme2word).read_bytes()) if self.f_rhyme2word else {}

        self.phyme = Phyme()

    def _phyme_get_rhyming_words(
        self,
        word,
        rhyme_type: Literal[
            "perfect", "family", "partner", "additive", "subtractive", "substitution", "assonance", "consonant"
        ] = "perfect",
        num_syllables: int | None = None,
    ) -> list[str]:
        """Get the words that rhyme with the given word according to Phyme.

        Args:
            word: Word to rhyme with.
            rhyme_type: Type of rhyme. For example, "perfect" rhymes DOG with COG and "consonant" rhymes CAT with
                BOT.
            num_syllables: Number of syllables, passed on to Phyme.

        Returns:
            The sorted rhyming words.

        Raises:
            ValueError: If the rhyme type is unknown.
            KeyError: If Phyme does not know the word.
        """
        if rhyme_type == "perfect":
            # find perfect rhymes. DOG -> COG
            rhyming = self.phyme.get_perfect_rhymes(word, num_syllables=num_syllables)
        elif rhyme_type == "family":
            # find rhymes with the same vowels and consonants of the same type (fricative, plosive, etc)
            # and voicing (voiced or unvoiced). FOB -> DOG
            rhyming = self.phyme.get_family_rhymes(word, num_syllables=num_syllables)
        elif rhyme_type == "partner":
            # find rhymes with the same vowels and consonants of the same type, regardless of voicing. HAWK -> DOG
            rhyming = self.phyme.get_partner_rhymes(word, num_syllables=num_syllables)
        elif rhyme_type == "additive":
            # find rhymes with the same vowels and consonants, as well as any extra consonants. DUDES -> DUES
            rhyming = self.phyme.get_additive_rhymes(word, num_syllables=num_syllables)
        elif rhyme_type == "subtractive":
            # find rhymes with the same vowels and a subset of the same consonants. DUDE -> DO
            rhyming = self.phyme.get_subtractive_rhymes(word, num_syllables=num_syllables)
        elif rhyme_type == "substitution":
            # find rhymes with the same vowels and some of the same consonants, with some swapped out for
            # other consonants. FACTOR -> FASTER
            rhyming = self.phyme.get_substitution_rhymes(word, num_syllables=num_syllables)
        elif rhyme_type == "assonance":
            # find rhymes with the same vowels and arbitrary consonants. CASH -> CATS
            rhyming = self.phyme.get_assonance_rhymes(word, num_syllables=num_syllables)
        elif rhyme_type == "consonant":
            # find word that do not have the same vowels, but have the same consonants. CAT -> BOT
            rhyming = self.phyme.get_consonant_rhymes(word, num_syllables=num_syllables)
        else:
            raise ValueError(
                "Invalid rhyme type. Must be one of 'perfect', 'family', 'partner', 'additive', 'subtractive',"
                " 'substitution', 'assonance', 'consonant'."
            )

        rhyming = sorted({re.sub(r"\(\d+\)$", "", word) for rhyme_words in rhyming.values() for word in rhyme_words})

        return rhyming

    def get_rhyming_words(
        self,
        word: str,
        phyme_rhyme_type: Literal[
            "perfect", "family", "partner", "additive", "subtractive", "substitution", "assonance", "consonant"
        ] = "perfect",
        phyme_num_syllables: int | None = None,
        include_input_word: bool = True,
    ) -> list[str]:
        rhyming_words = []
        if self.custom_word2rhyme and word in self.custom_word2rhyme:
            rhyme = self.custom_word2rhyme[word][-1]
            with contextlib.suppress(KeyError):
                rhyming_words = list(self.custom_rhyme2words[rhyme])

        with contextlib.suppress(KeyError):
            rhyming_words.extend(self._phyme_get_rhyming_words(word, phyme_rhyme_type, phyme_num_syllables))

        rhyming_words = [word.strip(string.punctuation) for word in rhyming_words]
        if include_input_word:
            rhyming_words.append(word)
        rhyming_words = sorted(set(rhyming_words))

        return rhyming_words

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
