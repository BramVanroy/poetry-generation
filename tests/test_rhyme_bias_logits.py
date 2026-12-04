from types import SimpleNamespace

import torch

from poetry_gen.metrics import SyllableCountMetric
from poetry_gen.processors.rhyme_bias_logits import RhymeBiasLogitsProcessor

VOCAB = {"<eos>": 0, "Ġlight": 1, "Ġdelight": 2, "Ġthe": 3, "Ġwalked": 4, "Ġhome": 5}
ID2TOKEN = {token_id: token for token, token_id in VOCAB.items()}


def allowed_after(input_ids: list[int], goal: int) -> list[int]:
    tokenizer = SimpleNamespace(
        eos_token_id=0,
        get_vocab=lambda: VOCAB,
        encode=lambda text, add_special_tokens: [VOCAB[text.replace(" ", "Ġ")]],
        decode=lambda ids, skip_special_tokens: "".join(ID2TOKEN[int(i)] for i in ids).replace("Ġ", " "),
    )
    processor = RhymeBiasLogitsProcessor(
        tokenizer=tokenizer,
        syllable_metric=SyllableCountMetric(),
        rhyme_words=["light", "delight"],
        line_len_goal=goal,
        prompt_length=1,
    )
    scores = processor(torch.tensor([input_ids]), torch.zeros(1, len(VOCAB)))
    return torch.isfinite(scores[0]).nonzero().flatten().tolist()


def test_last_syllables_are_rhyme_words_or_words_of_one_syllable():
    # After the prompt token: "walked home" has 2 of 3 syllables, "walked" has 1 of 3.
    assert allowed_after([3, 4, 5], goal=3) == [1]
    assert allowed_after([3, 4], goal=3) == [1, 2, 3, 4, 5]
    assert allowed_after([3, 4], goal=5) == [0, 1, 2, 3, 4, 5]


def test_sequence_ends_after_a_rhyme_word_that_completes_the_line():
    assert allowed_after([3, 4, 5, 1], goal=3) == [0]
