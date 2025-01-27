from dataclasses import dataclass

from poetry_gen.metrics.base import Metric, Score


@dataclass
class SyllableCountMetric(Metric):
    name = "Syllable Count"
    return_key = "syllable_count"
    higher_is_better = True
    requires_past_lines = True

    num_syllables: int

    def score(self, line: str, past_lines: list[str]) -> Score:
        raise NotImplementedError
        # num_sylls = naive_count_syllables(line)[1]
        # # Score between 0. and 1.
        # # TODO: verify
        # score = 1 - abs(num_sylls - self.num_syllables) / self.num_syllables

        # return Score(
        #     name=self.return_key,
        #     value=score,
        #     higher_is_better=self.higher_is_better,
        # )

    def batch_score(self, lines: list[str], past_lines: list[str]) -> list[Score]:
        return [self.score(line, past_lines) for line in lines]
