from types import SimpleNamespace

import torch

from poetry_gen.processors.rhyme_bias_logits import RhymeBiasLogitsProcessor
from poetry_gen.rhymer import Rhymer


def test_rhyme_words_are_biased():
    vocab = {"alarm": 1, " alarm": 2}
    tokenizer = SimpleNamespace(pad_token_id=0, encode=lambda text, add_special_tokens: [vocab.get(text, 3)])
    processor = RhymeBiasLogitsProcessor(
        tokenizer=tokenizer,
        rhyme_scheme=["A", "A"],
        strength=2.0,
        max_rhyme_candidates_to_bias=1,
        verbose=False,
        current_line_idx=1,
        current_rhyme_letter="A",
        past_lines_list=["Down on the farm."],
        chosen_rhyme_words={"A": {"farm"}},
        rhymer_instance=Rhymer(),
    )

    scores = processor(torch.tensor([[4]]), torch.zeros(1, 5))

    assert processor.rhyming_token_sequences == [[1], [2]]
    assert scores.tolist() == [[0.0, 2.0, 2.0, 0.0, 0.0]]
