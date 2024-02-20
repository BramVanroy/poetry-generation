from dataclasses import dataclass, field

from poetry_gen.utils import LineScore


@dataclass
class Poem:
    poem: str
    rhyme_scheme: str
    rhyme_every: int
    success: bool
    candidates: list[list[tuple[str, LineScore]]] = field(default_factory=list)
