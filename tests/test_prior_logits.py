import gzip
import json
from types import SimpleNamespace

import torch

from poetry_gen.processors.prior_logits import InfusePriorLogits


def test_prior_changes_flat_but_not_peaked_distribution():
    prior = torch.tensor([0.7, 0.1, 0.1, 0.1])
    processor = InfusePriorLogits(prior, tokenizer_or_name=None, entropy_threshold=1.0)
    peaked = [0.0, 10.0, 0.0, 0.0]
    flat = [0.0, 0.0, 0.0, 0.0]
    scores = torch.tensor([peaked, flat])

    adjusted = processor(torch.tensor([[0], [0]]), scores)

    assert torch.equal(adjusted[0], scores[0])
    assert torch.allclose(adjusted[1].softmax(dim=-1), prior)


def test_token_gets_the_mean_prior_of_its_words_and_at_least_the_floor(tmp_path):
    # "artemis" shares its first token with "art".
    vocab = ["art", "artemis", "the", "paint"]
    nmf_file = tmp_path / "nmf.json.gz"
    with gzip.open(nmf_file, "wt", encoding="utf-8") as fhout:
        json.dump({"vocab": vocab, "nmf": [[0.6, 0.0], [0.1, 0.1], [0.0, 0.5], [0.3, 0.4]]}, fhout)
    first_tokens = {"art": 0, " art": 1, "artemis": 0, " artemis": 1, "the": 2, " the": 3, "paint": 4, " paint": 5}
    tokenizer = SimpleNamespace(vocab_size=7, encode=lambda text, add_special_tokens: [first_tokens[text]])

    prior = InfusePriorLogits.from_nmf(nmf_file, tokenizer_or_name=tokenizer, topic="art", floor=0.25).prior_log.exp()

    assert torch.allclose(prior, torch.tensor([0.425, 0.425, 0.25, 0.25, 0.3, 0.3, 0.25]))
