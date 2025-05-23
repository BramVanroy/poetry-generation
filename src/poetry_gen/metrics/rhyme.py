import string
from dataclasses import dataclass
from typing import ClassVar

from poetry_gen.metrics.base import Metric, Score
from poetry_gen.rhymer import Rhymer


@dataclass
class RhymeMetric(Metric):
    name: ClassVar[str] = "Rhyme"
    return_key: ClassVar[str] = "rhyme"
    higher_is_better: ClassVar[bool] = True
    requires_past_lines: ClassVar[bool] = True

    rhymer: Rhymer
    rhyme_scheme: str | list[str]

    def __post_init__(self):
        if isinstance(self.rhyme_scheme, list):
            self.rhyme_scheme = "".join(self.rhyme_scheme)

    def score(self, line: str, past_lines: list[str]) -> Score:
        """
        Calculate the rhyme score of a line based on the rhyme scheme. It checks whether the last word of the line
        rhymes with the previous lines according to the rhyme scheme. If this is the first line of the rhyming scheme,
        the score will be the number of rhyming words that can be found for it.

        :param line: the line to calculate the rhyme score of
        :param past_lines: the best lines of the poem so far
        :return: the rhyme score or None if the word to rhyme with or the current word is not in the rhyme dictionary
        """
        if not past_lines:
            return None
        curr_line_idx = len(past_lines)
        curr_rhyme_letter = self.rhyme_scheme[curr_line_idx]

        # If it is the first time a rhyme occurs, we can't calculate the score
        first_rhyme_idx = self.rhyme_scheme.index(curr_rhyme_letter)
        is_first_rhyme = curr_line_idx == first_rhyme_idx

        if is_first_rhyme:
            score = None
        else:
            prev_rhyme_word = past_lines[first_rhyme_idx].split()[-1].strip(string.punctuation)
            valid_rhyme_opts = set(self.rhymer.get_rhyming_words(prev_rhyme_word))
            last_word = line.split()[-1].strip(string.punctuation)

            if last_word in valid_rhyme_opts:
                score = 1.0
            else:
                score = 0.0

        return Score(
            name=self.return_key,
            value=score,
            higher_is_better=self.higher_is_better,
        )

    def batch_score(self, lines: list[str], past_lines: list[str]) -> list[Score]:
        if not past_lines:
            return None
        return [self.score(line, past_lines) for line in lines]
