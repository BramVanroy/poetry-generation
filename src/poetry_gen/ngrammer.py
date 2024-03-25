import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Literal

import numpy as np
import spacy
from spacy import Language


PROPERTY_ATTRS = {"token": "text", "pos": "pos_", "dep": "dep_", "lemma": "lemma_"}


@dataclass
class Ngrammer:
    property: Literal["token", "pos", "dep", "lemma"] = "token"
    spacy_model: str = "en_core_web_sm"
    nlp: Language | None = field(default=None, init=False)
    property_attr: str | None = field(default=None, init=False)

    def __post_init__(self):
        if self.property == "pos":
            self.nlp = spacy.load(self.spacy_model, disable=["parser", "ner", "lemmatizer"])
        elif self.property == "dep":
            self.nlp = spacy.load(self.spacy_model, disable=["ner", "lemmatizer"])
            self.property_attr = "pos_"
        elif self.property == "lemma":
            self.nlp = spacy.load(self.spacy_model, disable=["parser", "ner"])
        elif self.property != "token":
            raise ValueError("'property' must be one of 'token', 'pos', 'dep', or 'lemma'")

        self.property_attr = PROPERTY_ATTRS[self.property]

    def preprocess_data(self, data: list[str], num_workers: int = 1) -> list[str]:
        docs = self.nlp.pipe(data, n_process=num_workers)
        return [" ".join([getattr(t, self.property_attr) for t in doc]) for doc in docs]

    def build_lm(self, data: list[str], n: int, num_workers: int = 1, save_to: str | None = None):
        if self.property != "token":
            data = self.preprocess_data(data, num_workers=num_workers)
        ngramlm = NgramLM(n=n, lines=data)

        if save_to:
            ngramlm.to_json(save_to)

        return ngramlm


@dataclass
class NgramLM:
    n: int
    lines: list[str]
    include_smaller_ngrams: bool = True
    unk_token: str = "<UNK>"
    eos_token: str = "<EOS>"
    max_size: int = 100_000
    counts: dict[tuple[str, ...], dict[str, int]] | None = None
    probs: dict[tuple[str, ...], dict[str, float]] | None = None

    def build_ngram_counter(self):
        """
        Build an ngram counter of {ngram: {token: count}} to count how often a token follows an ngram.
        When include_smaller_ngrams is True, the counter will also include smaller ngrams, e.g. for n=3
        also unigrams and bigrams will be included.
        """
        counts = defaultdict(Counter)
        n_gen = range(1, self.n+1) if self.include_smaller_ngrams else [self.n]
        for n in n_gen:
            for line in self.lines:
                tokens = line.split() + [self.eos_token]
                for token_idx, token in enumerate(tokens):
                    ngram = tokens[max(0, token_idx - n) : token_idx]
                    ngram = [self.unk_token] * (n - 1 - len(ngram)) + ngram
                    counts[tuple(ngram)][token] += 1

        self.counts = dict(counts)

    def build_ngram_probs(self):
        probs = defaultdict(dict)
        for ngram, counter in self.counts.items():
            total = sum(counter.values())
            for token, count in counter.items():
                probs[ngram][token] = count / total

        self.probs = dict(probs)

    def calculate_perplexity(self, text: str, n: int | None = None):
        n = n or self.n
        tokens = text.split() + [self.eos_token]
        log_prob = 0
        for token_idx, token in enumerate(tokens):
            ngram = tokens[max(0, token_idx - n) : token_idx]
            ngram = [self.unk_token] * (n - 1 - len(ngram)) + ngram
            log_prob += np.log(self.probs[tuple(ngram)].get(token, 1e-100))  # Small number in case the token is unknown

        return np.exp(-log_prob / len(tokens))

    def to_json(self, fname: str):
        Path(fname).write_text(json.dumps(asdict(self)), encoding="utf-8")

    @classmethod
    def from_json(cls, fname: str):
        return cls(**json.loads(Path(fname).read_text(encoding="utf-8")))
