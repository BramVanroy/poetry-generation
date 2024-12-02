from dataclasses import dataclass

from poetry_gen.linescore import LineScore


@dataclass
class Poem:
    poem: str
    rhyme_scheme: str
    rhyme_after_n_syll: list[int]
    success: bool
    best_lines: list[str]
    candidates: list[list[tuple[str, LineScore]]]
