import warnings
from dataclasses import dataclass, field
from enum import StrEnum, auto
from typing import ClassVar

import torch
from sentence_transformers import SentenceTransformer
from tqdm import trange

from poetry_gen.metrics.base import Metric, Score
from poetry_gen.utils import auto_batch_size_reduction


warnings.filterwarnings("ignore", category=UserWarning)


class TargetSetSim(StrEnum):
    LAST_LINE = auto()
    MEAN = auto()
    FULL = auto()


@dataclass
class LineSemSimMetric(Metric):
    name: ClassVar[str] = "Line Semantic Similarity"
    return_key: ClassVar[str] = "line_semsim"
    higher_is_better: ClassVar[bool] = True
    requires_past_lines: ClassVar[bool] = True

    model: SentenceTransformer
    encode_kwargs: dict = field(default_factory=dict)
    target: TargetSetSim | str = TargetSetSim.LAST_LINE
    join_char: str = "\n"
    batch_size: int = 4
    auto_reduce_batch_size: bool = True
    verbose: bool = False

    def __post_init__(self):
        if isinstance(self.target, str):
            try:
                self.target = TargetSetSim[self.target.upper()]
            except KeyError as exc:
                raise ValueError(f"Invalid target: {self.target}. Valid targets: {list(TargetSetSim)}") from exc

    @auto_batch_size_reduction
    @torch.inference_mode()
    def _encode(self, texts: list[str]):
        return self.model.encode(texts, **self.encode_kwargs)

    def _encode_target(self, past_lines: list[str]):
        if self.target == TargetSetSim.LAST_LINE:
            return self._encode([past_lines[-1]])[0]
        elif self.target == TargetSetSim.MEAN:
            return self._encode(past_lines).mean(dim=0)
        elif self.target == TargetSetSim.FULL:
            return self._encode([self.join_char.join(past_lines)])[0]
        else:
            raise ValueError(f"Invalid target: {self.target}. Valid targets: {list(TargetSetSim)}")

    def score(self, line: str, past_lines: list[str]) -> Score:
        if not past_lines:
            return None
        return self.batch_score([line], past_lines)[0]

    def batch_score(self, lines: list[str], past_lines: list[str]) -> list[Score]:
        if not past_lines:
            return None
        target_embedding = self._encode_target(past_lines)
        sims = []
        for batch_idx in trange(
            0,
            len(lines),
            self.batch_size,
            disable=not self.verbose,
            desc="Calculating semantic similarity",
            leave=False,
        ):
            batch = lines[batch_idx : batch_idx + self.batch_size]
            embeddings = self.model.encode(batch)
            # Calculate similarity: matrix of bs x bs
            batch_sims = self.model.similarity(embeddings, [target_embedding] * len(batch))
            batch_sims = batch_sims[0, :].tolist()
            # Extract similarity of each line to target
            sims.extend(batch_sims)

        return [Score(name=self.return_key, value=sim, higher_is_better=self.higher_is_better) for sim in sims]
