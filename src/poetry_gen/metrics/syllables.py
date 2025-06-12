from dataclasses import dataclass
from typing import ClassVar

import pyphen

from poetry_gen.metrics.base import Metric, Score


@dataclass
class SyllableCountMetric(Metric):
    name: ClassVar[str] = "Syllable Count"
    return_key: ClassVar[str] = "syllable_count"
    higher_is_better: ClassVar[bool] = True
    requires_past_lines: ClassVar[bool] = True

    language: str = "en_US"
    line_lengths: list[int] | None = None

    def __post_init__(self):
        self.dic = pyphen.Pyphen(lang=self.language)

    def count_syllables_pyphen(self, line: str) -> int:
        line = line.strip()
        if not line:
            return 0
        # Pyphen returns hyphenated words, number of parts is num_syllables + 1
        # if it can hyphenate, otherwise it returns the word itself (1 syllable)
        # A more robust approach would be to sum syllables for each word.
        count = 0
        words = line.split()
        for word in words:
            hyphenated_word = self.dic.inserted(word)
            count += hyphenated_word.count("-") + 1
        return count

    def score(self, line: str, past_lines: list[str] | None = None) -> Score:
        curr_line_idx = len(past_lines) if past_lines else 0
        if self.line_lengths is None:
            raise ValueError("Line lengths must be provided when scoring.")
        
        num_req_syllables = self.line_lengths[curr_line_idx]
        # _, max_syll_naive = naive_count_syllables(line)  # Earlier naive method
        syll_count = self.count_syllables_pyphen(line)

        if num_req_syllables == 0:  # Avoid division by zero if target is 0 syllables
            score_val = 1.0 if syll_count == 0 else 0.0
        else:
            # Score is 1.0 for perfect match, decreases with distance from target
            # Normalized by target syllables to make deviation relative
            # Ensures score is between 0 and 1
            score_val = max(0.0, 1.0 - abs(syll_count - num_req_syllables) / num_req_syllables)

        return self.add_score(score_val)

    def batch_score(self, lines: list[str], past_lines: list[str] | None = None) -> list[Score]:
        return [self.score(line, past_lines) for line in lines]
