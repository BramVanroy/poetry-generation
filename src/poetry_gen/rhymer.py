import contextlib
import pickle
import re
import string
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import Literal

from Phyme import Phyme


@dataclass
class Rhymer:
    f_word2rhyme: str | PathLike | None = None
    f_rhyme2word: str | PathLike | None = None
    custom_word2rhyme: dict[str, tuple[str, ...]] = field(init=False, default_factory=dict)
    custom_rhyme2words: dict[str, list[str]] = field(init=False, default_factory=dict)

    def __post_init__(self):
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
