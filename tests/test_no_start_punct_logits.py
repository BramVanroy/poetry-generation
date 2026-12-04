from types import SimpleNamespace

import torch

from poetry_gen.processors.no_start_punct_logits import NoStartPunctLogits


def test_first_token_must_start_a_word_if_required():
    vocab = {"Ġthe": 0, "ents": 1, "Ġ,": 2}
    processor = NoStartPunctLogits(tokenizer=SimpleNamespace(vocab=vocab), prompt_length=2, require_word_start=True)

    scores = processor(torch.tensor([[0, 0]]), torch.zeros(1, 3))

    assert torch.isfinite(scores[0]).tolist() == [True, False, False]
