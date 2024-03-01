from dataclasses import dataclass, field


@dataclass
class LineScore:
    rhyme_score: float
    syllable_score: float
    ppl_poem: float
    ppl_line: float
    norm_ppl_poem: float | None = field(default=None, init=False)
    norm_ppl_line: float | None = field(default=None, init=False)
    score: float | None = field(default=None, init=False)

    @classmethod
    def norm_and_score(cls, linescores: list[tuple[str, "LineScore"]]) -> list[tuple[str, "LineScore"]]:
        # Set norm_ppl by normalizing `ppl` based on the min/max ppl values in the given linescores
        # Then, set the score by taking the harmonic mean of rhyme_score, syllable_score, and norm_ppl
        ppls_poem = [x[1].ppl_poem for x in linescores]
        min_ppl_poem, max_ppl_poem = min(ppls_poem), max(ppls_poem)

        ppls_line = [x[1].ppl_line for x in linescores]
        min_ppl_line, max_ppl_line = min(ppls_line), max(ppls_line)

        for line, linescore in linescores:
            # Avoid ZeroDivisionError when min==max
            if min_ppl_poem != max_ppl_poem:
                # between 0 and 1. 1-x so higher=better
                linescore.norm_ppl_poem = 1 - (linescore.ppl_poem - min_ppl_poem) / (max_ppl_poem - min_ppl_poem)
            else:
                linescore.norm_ppl_poem = 1

            if min_ppl_line != max_ppl_line:
                linescore.norm_ppl_line = 1 - (linescore.ppl_line - min_ppl_line) / (max_ppl_line - min_ppl_line)
            else:
                linescore.norm_ppl_line = 1

            # Add a small value to avoid division by zero
            linescore.score = 4 / (
                1 / max(0.000001, linescore.rhyme_score)
                + 1 / max(0.000001, linescore.syllable_score)
                + 1 / max(0.000001, linescore.norm_ppl_poem)
                + 1 / max(0.000001, linescore.norm_ppl_line)
            )

        # Sort by score
        return sorted(linescores, key=lambda x: x[1].score, reverse=True)


def naive_count_syllables(text: str) -> tuple[int, int]:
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
