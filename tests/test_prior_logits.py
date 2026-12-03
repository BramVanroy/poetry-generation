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
