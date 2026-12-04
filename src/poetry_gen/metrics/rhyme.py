import math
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
        """Calculate the rhyme score of a line based on the rhyme scheme. It checks whether the last word of the line
        rhymes with the previous lines according to the rhyme scheme. If this is the first line of the rhyming scheme,
        the score is log(1 + n), with n the number of rhyme options of its last word, at most 10.

        Args:
            line: The line to calculate the rhyme score of.
            past_lines: The best lines of the poem so far.

        Returns:
            The rhyme score, or None for the only line of its letter.
        """
        curr_line_idx = len(past_lines) if past_lines else 0
        curr_rhyme_letter = self.rhyme_scheme[curr_line_idx]

        first_rhyme_idx = self.rhyme_scheme.index(curr_rhyme_letter)
        is_first_rhyme = curr_line_idx == first_rhyme_idx

        if is_first_rhyme and self.rhyme_scheme.count(curr_rhyme_letter) == 1:
            score = None
        elif is_first_rhyme:
            score = math.log1p(min(len(self.rhymer.get_rhyme_options(Rhymer.last_word(line))), 10))
        else:
            score = float(Rhymer.rhymes(Rhymer.last_word(past_lines[first_rhyme_idx]), Rhymer.last_word(line)))

        return self.add_score(score)

    def batch_score(self, lines: list[str], past_lines: list[str]) -> list[Score]:
        return [self.score(line, past_lines) for line in lines]
