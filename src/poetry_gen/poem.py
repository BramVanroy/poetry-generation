from dataclasses import dataclass, field

from poetry_gen.utils import LineScore


@dataclass
class Poem:
    poem: str
    rhyme_scheme: str
    rhyme_every: int
    success: bool
    best_lines: list[str]
    candidates: list[list[tuple[str, LineScore]]]
