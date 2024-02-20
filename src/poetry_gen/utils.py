from collections import namedtuple
from dataclasses import dataclass
from typing import NamedTuple


def count_syllables(text: str) -> tuple[int, int]:
    """
    Estimates the minimum and maximum number of syllables in a word.

    Parameters:
    - text (str): The text to analyze. Will be split on white-space and individual tokens will be analyzed.
    - verbose (bool, optional): If True, prints debug information. Default is False.

    Returns:
    - tuple: A pair of integers (min_syllables, max_syllables) representing the
      estimated minimum and maximum number of syllables in the word.
    """
    vowels = set("aeiou")
    text = text.lower()
    min_syll = 0
    max_syll = 0
    on_vowel = False
    in_diphthong = False
    last_char = ""

    for word in text.split():
        for c in word:
            is_vowel = c in vowels or (c == "y" and last_char not in vowels)

            if is_vowel:
                if not on_vowel:
                    # Transition from consonant to vowel marks a new syllable.
                    min_syll += 1
                    max_syll += 1
                    in_diphthong = False
                elif not in_diphthong and c != last_char:
                    # Multiple vowels mark a diphthong, which may increase the syllable count.
                    max_syll += 1
                    in_diphthong = True
            else:
                in_diphthong = False

            on_vowel = is_vowel
            last_char = c

        # Adjust syllable count for special cases at the end of the word
        if word.endswith("e") and len(word) > 1 and word[-2] not in vowels:
            # Final 'e' is usually silent unless the word is a single character.
            min_syll = max(1, min_syll - 1)
        if word.endswith("y") and not on_vowel:
            # Final 'y' following a consonant can add a syllable.
            max_syll += 1

    return min_syll, max_syll


LineScore = namedtuple("LineScore", ["rhyme_score", "syllable_score", "ppl"])
