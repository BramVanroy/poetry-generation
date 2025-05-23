from dataclasses import dataclass, field
from typing import ClassVar

import torch
import torch.nn.functional as F
from tqdm import trange
from transformers import PreTrainedModel, PreTrainedTokenizer

from poetry_gen.metrics.base import Metric, Score
from poetry_gen.utils import auto_batch_size_reduction


@dataclass
class LinePPLMetric(Metric):
    """Calculate the perplexity of a line of text using a given language model."""

    name: ClassVar[str] = "Line Perplexity"
    return_key: ClassVar[str] = "line_ppl"
    higher_is_better: ClassVar[bool] = False
    requires_past_lines: ClassVar[bool] = False

    model: PreTrainedModel
    tokenizer: PreTrainedTokenizer
    encode_kwargs: dict = field(default_factory=dict)
    batch_size: int = 4
    auto_reduce_batch_size: bool = True
    verbose: bool = False
    pad_token_id: int = field(default=None, init=False)

    def __post_init__(self):
        self.pad_token_id = self.tokenizer.pad_token_id

    def score(self, line: str) -> Score:
        return self.batch_score([line])[0]

    @auto_batch_size_reduction
    @torch.inference_mode()
    def _encode(self, texts: list[str]):
        encoded = self.tokenizer(texts, return_tensors="pt", padding=True).to(self.model.device)
        target_ids = encoded.input_ids.clone()
        outputs = self.model(**encoded, labels=target_ids, **self.encode_kwargs)
        return outputs.logits, encoded.input_ids

    def batch_score(self, lines: list[str]) -> list[Score]:
        ppls = []
        for batch_idx in trange(
            0, len(lines), self.batch_size, disable=not self.verbose, desc="Calculating perplexities", leave=False
        ):
            batch = lines[batch_idx : batch_idx + self.batch_size]
            batch_logits, batch_labels = self._encode(batch)
            batch_mask = batch_labels != self.pad_token_id

            for logits, labels, mask in zip(batch_logits, batch_labels, batch_mask):
                # Shift so that tokens < n predict n
                shift_logits = logits[:-1, :].contiguous()
                shift_labels = labels[1:].contiguous()
                shift_mask = mask[1:].contiguous()

                # No reduction so that we can reduce (mean) manually after masking out the padding tokens
                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), reduction="none"
                )
                masked_loss = loss * shift_mask.view(-1)
                seq_loss = masked_loss.sum() / shift_mask.sum()
                ppl = torch.exp(seq_loss)
                ppls.append(None if ppl.isnan() else ppl.item())

        return [Score(name=self.return_key, value=ppl, higher_is_better=self.higher_is_better) for ppl in ppls]


@dataclass
class PoemPPLMetric(LinePPLMetric):
    """Calculate the perplexity of a poem using a given language model. Identical to LinePPLMetric except for the name
    and return key."""

    name = "Poem Perplexity"
    return_key = "poem_ppl"

    def score(self, poem: str) -> Score:
        return self.batch_score([poem])[0]

    @torch.inference_mode()
    @auto_batch_size_reduction
    def batch_score(self, poems: list[str]) -> list[Score]:
        return super().batch_score(poems)
