from dataclasses import field

import torch
import torch.nn.functional as F
from tqdm import trange
from transformers import PreTrainedModel, PreTrainedTokenizer

from poetry_gen.metrics.base import Metric, Score
from poetry_gen.utils import auto_batch_size_reduction


class LinePPLMetric(Metric):
    name = "Line Perplexity"
    return_key = "line_ppl"
    higher_is_better = False

    model: PreTrainedModel
    tokenizer: PreTrainedTokenizer
    model_kwargs: dict = field(default_factory=dict)
    batch_size: int = 4
    auto_reduce_batch_size: bool = True
    verbose: bool = False

    @torch.inference_mode()
    def score(self, line: str) -> Score:
        return self.batch_score([line])[0]

    @torch.inference_mode()
    @auto_batch_size_reduction
    def batch_score(self, lines: list[str]) -> list[Score]:
        ppls = []
        for batch_idx in trange(
            0, len(lines), self.batch_size, disable=not self.verbose, desc="Calculating perplexities", leave=False
        ):
            batch = lines[batch_idx : batch_idx + self.batch_size]
            encoded = self.tokenizer(batch, return_tensors="pt", padding=True).to(self.model.device)
            target_ids = encoded.input_ids.clone()
            outputs = self.model(**encoded, labels=target_ids, **self.model_kwargs)
            batch_logits = outputs.logits.detach()
            batch_labels = encoded.input_ids

            for logits, labels in zip(batch_logits, batch_labels):
                # Shift so that tokens < n predict n
                shift_logits = logits[:-1, :].contiguous()
                shift_labels = labels[1:].contiguous()

                loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
                ppl = torch.exp(loss)
                ppls.append(None if ppl.isnan() else ppl.item())

        return [Score(name=self.return_key, value=ppl, higher_is_better=self.higher_is_better) for ppl in ppls]


class PoemPPLMetric(LinePPLMetric):
    name = "Poem Perplexity"
    return_key = "poem_ppl"

    @torch.inference_mode()
    def score(self, poem: str) -> Score:
        return self.batch_score([poem])[0]

    @torch.inference_mode()
    @auto_batch_size_reduction
    def batch_score(self, poems: list[str]) -> list[Score]:
        return super().batch_score(poems)
