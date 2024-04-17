from dataclasses import dataclass, field
from statistics import harmonic_mean


@dataclass
class LineScore:
    rhyme_score: float
    syllable_score: float
    ppl_poem: float
    ppl_line: float
    norm_rhyme_score: float | None = field(default=None, init=False)
    norm_syllable_score: float | None = field(default=None, init=False)
    norm_ppl_poem: float | None = field(default=None, init=False)
    norm_ppl_line: float | None = field(default=None, init=False)

    score: float | None = field(default=None, init=False)

    def __post_init__(self):
        if any(score < 0 for score in [self.rhyme_score, self.syllable_score, self.ppl_poem, self.ppl_line]):
            raise ValueError("Scores must be positive or 0.")

    @staticmethod
    def _get_attr_min_max(linescores: list[tuple[str, "LineScore"]], attr: str):
        all_scores = [getattr(linescore[1], attr) for linescore in linescores]
        return min(all_scores), max(all_scores)

    def _norm_attribute(self, min_attr: float | int, max_attr: float | int, attr: str):
        if min_attr == max_attr:
            value = 1.0
        else:
            value = (getattr(self, attr) - min_attr) / (max_attr - min_attr)
        setattr(self, f"norm_{attr}", value)

    @classmethod
    def norm_score_sort(cls, linescores: list[tuple[str, "LineScore"]]) -> list[tuple[str, "LineScore"]]:
        min_rhyme_score, max_rhyme_score = cls._get_attr_min_max(linescores, "rhyme_score")
        min_syll_score, max_syll_score = cls._get_attr_min_max(linescores, "syllable_score")
        min_ppl_poem, max_ppl_poem = cls._get_attr_min_max(linescores, "ppl_poem")
        min_ppl_line, max_ppl_line = cls._get_attr_min_max(linescores, "ppl_line")

        for line, linescore in linescores:
            linescore._norm_attribute(min_rhyme_score, max_rhyme_score, "rhyme_score")
            linescore._norm_attribute(min_syll_score, max_syll_score, "syllable_score")
            linescore._norm_attribute(min_ppl_poem, max_ppl_poem, "ppl_poem")
            linescore._norm_attribute(min_ppl_line, max_ppl_line, "ppl_line")
            scores = [
                linescore.norm_rhyme_score,
                linescore.norm_syllable_score,
                1.0 - linescore.norm_ppl_poem,
                1.0 - linescore.norm_ppl_line,
            ]

            # Add a small value to avoid division by zero
            scores = [score + 1e-20 for score in scores]
            linescore.score = harmonic_mean(scores)

        # Sort by score
        linescores = sorted(linescores, key=lambda x: x[1].score, reverse=True)
        # Sort so that the items with a rhyme score of zero are moved to the back
        linescores = sorted(linescores, key=lambda x: x[1].rhyme_score == 0.0)
        return linescores
