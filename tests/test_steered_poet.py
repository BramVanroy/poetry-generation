import types

import torch
from transformers import PreTrainedModel, PretrainedConfig

from poetry_gen.poet import SteeredPoet


class DummyTokenizer:
    def __init__(self):
        self.pad_token_id = 0
        self.eos_token_id = 0
        self.eos_token = "<eos>"
        self.pad_token = "<pad>"

    def __call__(self, _text, return_tensors=None):
        input_ids = torch.tensor([[1, 2]])
        return DummyBatch({"input_ids": input_ids})

    def encode(self, _text, add_special_tokens=False):
        return [1]

    def batch_decode(self, tokens, skip_special_tokens=True):
        return ["decoded" for _ in tokens]


class DummyBatch(dict):
    def to(self, _device):
        return self


class DummyDecoderLayer(torch.nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.ones(hidden_size))

    def forward(self, hidden_states, **kwargs):
        return hidden_states + self.bias, None


class DummyDecoder(torch.nn.Module):
    def __init__(self, hidden_size: int, num_layers: int):
        super().__init__()
        self.layers = torch.nn.ModuleList([DummyDecoderLayer(hidden_size) for _ in range(num_layers)])


class DummyConfig(PretrainedConfig):
    model_type = "dummy"

    def __init__(self, hidden_size=4, num_hidden_layers=1, vocab_size=4, **kwargs):
        super().__init__(**kwargs)
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.vocab_size = vocab_size


class DummyModel(PreTrainedModel):
    config_class = DummyConfig

    def __init__(self, config: DummyConfig):
        super().__init__(config)
        self.embed = torch.nn.Embedding(config.vocab_size, config.hidden_size)
        torch.nn.init.ones_(self.embed.weight)
        self.decoder = DummyDecoder(config.hidden_size, config.num_hidden_layers)
        self.lm_head = torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        torch.nn.init.zeros_(self.lm_head.weight)
        self.model = types.SimpleNamespace(layers=self.decoder.layers)

    @property
    def device(self):
        return next(self.parameters()).device

    def forward(self, input_ids=None, output_hidden_states=False, use_cache=False, **kwargs):
        hidden = self.embed(input_ids)
        hidden_states = [hidden]
        for layer in self.decoder.layers:
            hidden, _ = layer(hidden)
            hidden_states.append(hidden)
        logits = self.lm_head(hidden)

        return types.SimpleNamespace(logits=logits, hidden_states=tuple(hidden_states))


class DummySAE(torch.nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.encoder = torch.nn.Linear(hidden_size, hidden_size, bias=False)
        self.decoder = torch.nn.Linear(hidden_size, hidden_size, bias=False)
        torch.nn.init.eye_(self.encoder.weight)
        torch.nn.init.eye_(self.decoder.weight)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)


class DummyAggregator:
    consider_higher_better = True


class DummyMetrics:
    score_aggregator = DummyAggregator()


class DummyRhymer:
    def get_rhyming_words(self, word):
        return [word]


def test_steered_poet_adds_steering_vector():
    config = DummyConfig(hidden_size=4, num_hidden_layers=1, vocab_size=4)
    model = DummyModel(config)
    tokenizer = DummyTokenizer()
    sae = DummySAE(hidden_size=4)

    poet = SteeredPoet(
        model_or_model_name=model,
        tokenizer=tokenizer,
        rhymer=DummyRhymer(),
        combined_metrics=DummyMetrics(),
        line_lengths=1,
        rhyme_scheme="A",
        num_candidates=1,
        batch_size=1,
        sparse_autoencoder=sae,
        steering_layers=[0],
        steering_coefficients=1.0,
    )

    batch = tokenizer("topic", return_tensors="pt")
    baseline = model(**batch, output_hidden_states=True, use_cache=False).hidden_states[1]

    steer_vectors = poet._build_steering_vectors("topic")
    handles = poet._register_steering_hooks(steer_vectors)
    steered = model(**batch, output_hidden_states=True, use_cache=False).hidden_states[1]
    for handle in handles:
        handle.remove()

    expected = baseline + steer_vectors[0]
    assert torch.allclose(steered, expected)
