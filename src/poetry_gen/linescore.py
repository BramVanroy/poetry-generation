from dataclasses import dataclass, field
from statistics import harmonic_mean


@dataclass
class LineScore:
    rhyme_score: float
    syllable_score: float
    ppl_poem: float
    ppl_line: float
    norm_rhyme_score: float | None = field(default=None, init=False)
    norm_ppl_poem: float | None = field(default=None, init=False)
    norm_ppl_line: float | None = field(default=None, init=False)

    score: float | None = field(default=None, init=False)

    @staticmethod
    def _get_attr_min_max(linescores: list[tuple[str, "LineScore"]], attr: str):
        all_scores = [getattr(linescore[1], attr) for linescore in linescores]
        return min(all_scores), max(all_scores)

    def _norm_attribute(self, min_attr: float | int, max_attr: float | int, attr: str):
        value = 1 - (getattr(self, attr) - min_attr) / (max_attr - min_attr) if min_attr != max_attr else 1
        setattr(self, f"norm_{attr}", value)

    @classmethod
    def norm_and_score(cls, linescores: list[tuple[str, "LineScore"]]) -> list[tuple[str, "LineScore"]]:
        # Set norm_ppl by normalizing `ppl` based on the min/max ppl values in the given linescores
        # Then, set the score by taking the harmonic mean of rhyme_score, syllable_score, and norm_ppl
        min_rhyme_score, max_rhyme_score = cls._get_attr_min_max(linescores, "rhyme_score")
        min_ppl_poem, max_ppl_poem = cls._get_attr_min_max(linescores, "ppl_poem")
        min_ppl_line, max_ppl_line = cls._get_attr_min_max(linescores, "ppl_line")

        for line, linescore in linescores:
            # Avoid ZeroDivisionError when min==max
            # between 0 and 1. 1-x so higher=better
            linescore._norm_attribute(min_rhyme_score, max_rhyme_score, "rhyme_score")
            linescore._norm_attribute(min_ppl_poem, max_ppl_poem, "ppl_poem")
            linescore._norm_attribute(min_ppl_line, max_ppl_line, "ppl_line")

            # Add a small value to avoid division by zero
            linescore.score = harmonic_mean(
                [
                    linescore.norm_rhyme_score,
                    linescore.syllable_score,
                    linescore.norm_ppl_poem,
                    linescore.norm_ppl_line,
                ]
            )

        # Sort by score
        linescores = sorted(linescores, key=lambda x: x[1].score, reverse=True)
        # Sort so that the items with a rhyme score of zero are moved to the back
        linescores = sorted(linescores, key=lambda x: x[1].rhyme_score == 0)
        return linescores
