from dataclasses import dataclass, field
from typing import ClassVar

import torch
import torch.nn.functional as F
from tqdm import trange
from transformers import PreTrainedModel, PreTrainedTokenizer

from poetry_gen.metrics.base import Metric, Score
from poetry_gen.utils import auto_batch_size_reduction


@dataclass
class LineNLLMetric(Metric):
    """Calculate the avg. token negative log-likelihood of a line of text using a given language model. With
    `last_word_only`, the score is the summed NLL of the tokens of the last word instead.
    """

    name: ClassVar[str] = "Line Avg. Token NLL"
    return_key: ClassVar[str] = "line_nll"
    higher_is_better: ClassVar[bool] = False
    requires_past_lines: ClassVar[bool] = False

    model: PreTrainedModel
    tokenizer: PreTrainedTokenizer
    encode_kwargs: dict = field(default_factory=dict)
    batch_size: int = 4
    auto_reduce_batch_size: bool = True
    verbose: bool = False
    last_word_only: bool = False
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

    def batch_score(self, lines: list[str], exp: bool = False) -> list[Score]:
        scores = []
        for batch_idx in trange(
            0, len(lines), self.batch_size, disable=not self.verbose, desc="Calculating perplexities", leave=False
        ):
            batch = lines[batch_idx : batch_idx + self.batch_size]
            batch_logits, batch_labels = self._encode(batch)
            batch_mask = batch_labels != self.pad_token_id

            for text, logits, labels, mask in zip(batch, batch_logits, batch_labels, batch_mask, strict=False):
                # Shift so that tokens < n predict n
                shift_logits = logits[:-1, :].contiguous()
                shift_labels = labels[1:].contiguous()
                shift_mask = mask[1:].contiguous()
                if self.last_word_only:
                    # A word at the end of a text has the same tokens as the word alone after a space.
                    num_word_tokens = len(self.tokenizer([f" {text.split()[-1]}"]).input_ids[0])
                    last_label_idx = mask.nonzero().max().item() - 1
                    positions = torch.arange(len(shift_mask), device=shift_mask.device)
                    shift_mask = shift_mask & (positions > last_label_idx - num_word_tokens)

                # No reduction so that we can reduce (mean) manually after masking out the padding tokens
                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), reduction="none"
                )
                masked_loss = loss * shift_mask.view(-1)
                num_tokens = 1 if self.last_word_only else shift_mask.sum() + 1e-8  # Avoid division by zero
                avg_nll_loss = masked_loss.sum() / num_tokens
                if exp:
                    # Effectively calculating perplexity
                    scores.append(torch.exp(avg_nll_loss).item())
                else:
                    # Return the average negative log-likelihood
                    scores.append(avg_nll_loss.item())

        return [self.add_score(value=val) for val in scores]


@dataclass
class PoemNLLMetric(LineNLLMetric):
    """Calculate the avg. token negative log-likelihood of a poem using a given language model."""

    name: ClassVar[str] = "Poem Avg. Token NLL"
    return_key: ClassVar[str] = "poem_nll"
    requires_full_poem: ClassVar[bool] = True

    def score(self, poem: str) -> Score:
        return self.batch_score([poem])[0]

    @torch.inference_mode()
    @auto_batch_size_reduction
    def batch_score(self, poems: list[str]) -> list[Score]:
        return super().batch_score(poems)


@dataclass
class LinePPLMetric(LineNLLMetric):
    """Calculate the perplexity of a line of text using a given language model."""

    name: ClassVar[str] = "Line Avg. Token PPL"
    return_key: ClassVar[str] = "line_ppl"

    def batch_score(self, lines: list[str]) -> list[Score]:
        """Calculate the perplexity of each line in the batch."""
        return super().batch_score(lines, exp=True)


@dataclass
class PoemPPLMetric(LinePPLMetric):
    """Calculate the perplexity of a poem using a given language model. Identical to LinePPLMetric except for the name
    and return key, and requires_full_poem=True.
    """

    name: ClassVar[str] = "Poem Avg. Token Perplexity"
    return_key: ClassVar[str] = "poem_ppl"
    requires_full_poem: ClassVar[bool] = True

    def score(self, poem: str) -> Score:
        return self.batch_score([poem])[0]

    @torch.inference_mode()
    @auto_batch_size_reduction
    def batch_score(self, poems: list[str]) -> list[Score]:
        return super().batch_score(poems)
