from pathlib import Path
from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from poetry_gen.metrics import MeanAggregator, MetricCombinator
from poetry_gen.poet import Poet


def tiny_model() -> GPT2LMHeadModel:
    return GPT2LMHeadModel(GPT2Config(vocab_size=4, n_positions=8, n_embd=4, n_layer=1, n_head=1))


def tiny_tokenizer() -> PreTrainedTokenizerFast:
    backend = Tokenizer(WordLevel({"<pad>": 0, "<eos>": 1, "<unk>": 2, "art": 3}, unk_token="<unk>"))
    return PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>")


def combinator() -> MetricCombinator:
    return MetricCombinator(metrics=[], score_aggregator=MeanAggregator())


def test_poet_loads_model_and_tokenizer_from_name(tmp_path: Path):
    tiny_model().save_pretrained(tmp_path)
    tiny_tokenizer().save_pretrained(tmp_path)

    poet = Poet(model_or_model_name=str(tmp_path), rhymer=SimpleNamespace(), combined_metrics=combinator())

    assert isinstance(poet.model, GPT2LMHeadModel)
    assert poet.tokenizer.convert_tokens_to_ids("art") == 3


def test_poet_keeps_pad_token_with_id_zero():
    poet = Poet(
        model_or_model_name=tiny_model(),
        tokenizer=tiny_tokenizer(),
        rhymer=SimpleNamespace(),
        combined_metrics=combinator(),
    )
    assert poet.tokenizer.pad_token == "<pad>"


@pytest.mark.parametrize("line_lengths", [[5, 7], [5, 7, 5, 7]])
def test_poet_rejects_line_lengths_that_differ_from_rhyme_scheme(line_lengths: list[int]):
    with pytest.raises(ValueError, match="line_lengths"):
        Poet(
            model_or_model_name=tiny_model(),
            tokenizer=tiny_tokenizer(),
            rhymer=SimpleNamespace(),
            combined_metrics=combinator(),
            line_lengths=line_lengths,
            rhyme_scheme="ABA",
        )
