from pathlib import Path
from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from poetry_gen.metrics import MeanAggregator, MetricCombinator
from poetry_gen.metrics.aggregator import SimpleAggregator
from poetry_gen.metrics.base import Metric, Score
from poetry_gen.metrics.normalizer import MinMaxNormalizer
from poetry_gen.poet import Poet
from poetry_gen.rhymer import Rhymer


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


class LineLengthMetric(Metric):
    name = "Line Length"
    higher_is_better = True
    requires_past_lines = False

    def score(self, line: str) -> Score:
        return self.add_score(float(len(line)))

    def batch_score(self, lines: list[str]) -> list[Score]:
        return [self.score(line) for line in lines]


@pytest.mark.parametrize("consider_higher_better", [True, False])
@pytest.mark.parametrize("normalizer", [None, MinMaxNormalizer()])
def test_poet_chooses_the_best_line_in_both_directions(
    normalizer: MinMaxNormalizer | None, consider_higher_better: bool
):
    aggregator = SimpleAggregator(
        use_norm_scores=normalizer is not None, consider_higher_better=consider_higher_better
    )
    poet = Poet(
        model_or_model_name=tiny_model(),
        tokenizer=tiny_tokenizer(),
        rhymer=SimpleNamespace(),
        combined_metrics=MetricCombinator([LineLengthMetric()], aggregator, normalizer),
    )
    assert poet.choose_best_line(["art", "some longer art", "my art"], 0, None) == "some longer art"


def test_candidates_have_single_spaces_and_keep_their_order(monkeypatch: pytest.MonkeyPatch):
    decoded = ["  zebra\n\nart ", "art  art", "zebra art", "art art"]
    poet = Poet(
        model_or_model_name=tiny_model(),
        tokenizer=tiny_tokenizer(),
        rhymer=SimpleNamespace(),
        combined_metrics=combinator(),
        num_candidates=len(decoded),
        batch_size=len(decoded),
    )
    monkeypatch.setattr(poet.tokenizer, "batch_decode", lambda *args, **kwargs: decoded)

    assert poet._generate_line_candidates("art", line_idx=1, syll_len=7, max_new_tokens=1) == ["zebra art", "art art"]


@pytest.mark.parametrize(
    ("candidates", "expected"),
    [(["at the end of the", "my art"], "my art"), (["a very long ornam", "my art !"], "my art !")],
)
def test_weak_line_ends_lose_from_strong_ones(candidates: list[str], expected: str):
    poet = Poet(
        model_or_model_name=tiny_model(),
        tokenizer=tiny_tokenizer(),
        rhymer=SimpleNamespace(),
        combined_metrics=MetricCombinator([LineLengthMetric()], SimpleAggregator()),
    )
    assert poet.choose_best_line(candidates, 0, None) == expected


def test_later_line_of_a_rhyme_group_gets_the_unused_rhyme_options(monkeypatch: pytest.MonkeyPatch):
    poet = Poet(
        model_or_model_name=tiny_model(),
        tokenizer=tiny_tokenizer(),
        rhymer=Rhymer(allowed_words={"farm", "harm", "alarm", "charm"}),
        combined_metrics=MetricCombinator([LineLengthMetric()], SimpleAggregator()),
        rhyme_scheme="ABAA",
    )
    lines = iter(["Down on the Farm.", "a house", "she raised the alarm", "no harm"])
    received = []

    def generate(prompt, *, rhyme_words=None, **kwargs):
        received.append(rhyme_words)
        return [next(lines)]

    monkeypatch.setattr(poet, "_generate_line_candidates", generate)
    poet.generate_poem("Down")

    assert received == [None, None, ["alarm", "charm", "harm"], ["charm", "harm"]]


def test_iter_poem_yields_each_line_with_its_ranked_candidates(monkeypatch: pytest.MonkeyPatch):
    poet = Poet(
        model_or_model_name=tiny_model(),
        tokenizer=tiny_tokenizer(),
        rhymer=Rhymer(allowed_words={"farm", "harm", "alarm", "charm"}),
        combined_metrics=MetricCombinator([LineLengthMetric()], SimpleAggregator()),
        rhyme_scheme="AA",
    )
    candidates = iter([["the farm", "Down on the Farm."], ["no harm", "she raised the alarm"]])
    monkeypatch.setattr(poet, "_generate_line_candidates", lambda *args, **kwargs: next(candidates))

    lines = list(poet.iter_poem("Down"))

    assert [line.text for line in lines] == ["Down on the Farm.", "she raised the alarm"]
    assert [line.rhyme_words for line in lines] == [None, ["alarm", "charm", "harm"]]
    assert [cand.text for cand in lines[1].candidates] == ["she raised the alarm", "no harm"]
    assert lines[1].candidates[0].metric_scores[0].value == len("she raised the alarm")
