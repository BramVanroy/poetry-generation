import json
import pickle
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from enum import Enum

import numpy as np
import spacy
from tqdm import tqdm


class TextProperty(str, Enum):
    token = "token"
    pos = "pos"
    dep = "dep"
    lemma = "lemma"


def build_ngram_lm(
    n: int,
    texts: list[str],
    text_property: TextProperty = TextProperty.token,
    spacy_model: str = "en_core_web_sm",
    spacy_num_workers: int = 1,
    include_smaller_ngrams: bool = True,
    lm_model_name: str | None = None,
    unk_token: str = "<UNK>",
    eos_token: str = "<EOS>",
    max_size: int | None = 100_000,
    num_workers: int = 1,
    chunk_size: int = 10_000,
    save_to: str | None = None,
) -> "NgramLM":
    """
    Factory function to build an n-gram language model from a list of texts. The model can be used to calculate the
    perplexity of a text. The builder function allows for different text properties to be used, such as tokens, POS
    tags, dependencies, or lemmas. The model can be saved to a JSON file for later use.

    :param n: the n-gram size of the model. If 'include_smaller_ngrams' is True, the model will also include smaller
    n-grams, e.g. for n=3 also unigrams and bigrams will be included.
    :param texts: a list of texts to build the model from.
    :param text_property: the linguistic property to use for the n-grams. Can be one of 'token', 'pos', 'dep',
    or 'lemma'.
    :param spacy_model: the spaCy model to use for the text property. Defaults to 'en_core_web_sm'
    :param spacy_num_workers: the number of workers to use for parallel processing in the spaCy pipeline.
    :param include_smaller_ngrams: whether to include smaller n-grams when building the model.
    :param lm_model_name: the name that you would like to give to the model. Will only be used when serializing.
    :param unk_token: the token to use for unknown tokens.
    :param eos_token: the token to use for the end of a sentence.
    :param max_size: the maximum number of tokens to keep for each n-gram. If the number of tokens is larger than this,
    the rest will be aggregated into the UNK token. Defaults to 100_000.
    :param num_workers: the number of workers to use for parallel processing when building the LM.
    :param chunk_size: the number of texts to process in each process.
    :param save_to: the filename to save the model to. If None, the model will not be saved.
    :return: an NgramLM object.
    """

    if text_property != "token":
        if text_property == "pos":
            nlp = spacy.load(spacy_model, disable=["parser", "ner", "lemmatizer"])
        elif text_property == "dep":
            nlp = spacy.load(spacy_model, disable=["ner", "lemmatizer"])
        elif text_property == "lemma":
            nlp = spacy.load(spacy_model, disable=["parser", "ner"])
        else:
            raise ValueError("'property' must be one of 'token', 'pos', 'dep', or 'lemma'")

        property_attr = f"{text_property}_"
        docs = nlp.pipe(texts, n_process=spacy_num_workers)
        texts = [
            " ".join([getattr(t, property_attr) for t in doc])
            for doc in tqdm(docs, desc="Parsing...", total=len(texts))
        ]

    ngramlm = NgramLM(
        n=n,
        include_smaller_ngrams=include_smaller_ngrams,
        max_size=max_size,
        texts=texts,
        model_name=lm_model_name,
        unk_token=unk_token,
        eos_token=eos_token,
        num_workers=num_workers,
        chunk_size=chunk_size,
    )

    if save_to:
        if save_to.endswith(".json"):
            ngramlm.to_json(save_to)
        else:
            ngramlm.to_pickle(save_to)

    return ngramlm


@dataclass
class NgramLM:
    """
    Builds an n-gram language model from a list of lines. The model can be used to calculate the perplexity of a text.
    """

    n: int
    texts: list[str] | None = None
    model_name: str | None = None
    include_smaller_ngrams: bool = True
    unk_token: str = "<UNK>"
    eos_token: str = "<EOS>"
    max_size: int | None = 100_000
    num_workers: int = 1
    chunk_size: int = 10_000
    counts: dict[tuple[str, ...], dict[str, int]] | None = None
    probs: dict[tuple[str, ...], dict[str, float]] | None = None

    def __post_init__(self):
        self.build_ngram_counter()
        self.build_ngram_probs()

    def _process_counter_chunk(self, chunk: list[str], n: int, thread_id: int):
        counts = defaultdict(Counter)
        for line in tqdm(chunk, desc=f"Processing chunk #{thread_id} for n={n}", position=thread_id, leave=False):
            tokens = line.split() + [self.eos_token]
            for token_idx, token in enumerate(tokens):
                ngram = tokens[max(0, token_idx - n) : token_idx]
                ngram = [self.unk_token] * (n - 1 - len(ngram)) + ngram
                counts[tuple(ngram)][token] += 1

        return counts

    def build_ngram_counter(self):
        """
        Build an n-gram counter of {ngram: {token: count}} to count how often a token follows an n-gram.
        When include_smaller_ngrams is True, the counter will also include smaller ngrams, e.g. for n=3
        also unigrams and bigrams will be included. If `self.max_size` is set, only the most common tokens
        will be kept, the rest will be aggregated into an UNK token.
        """
        counts = defaultdict(Counter)
        n_gen = range(1, self.n + 1) if self.include_smaller_ngrams else [self.n]

        for n in tqdm(n_gen, desc="Building n-gram counter(s)", position=0):
            with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
                futures = [
                    executor.submit(
                        self._process_counter_chunk,
                        chunk=self.texts[idx : idx + self.chunk_size],
                        n=n,
                        thread_id=thread_id,
                    )
                    for thread_id, idx in enumerate(range(0, len(self.texts), self.chunk_size), 1)
                ]
                for future in as_completed(futures):
                    counted = future.result()
                    for ngram, counter in counted.items():
                        counts[ngram] += counter

        if self.max_size is not None:
            # Only keep the most common tokens, set the others to an aggregated UNK
            for ngram, counter in tqdm(counts.items(), total=len(counts), desc="Finding most common tokens"):
                total = sum(counter.values())
                if total > self.max_size:
                    num_tokens = 0
                    # Sort by most common tokens to at least keep those
                    counter = Counter(dict(sorted(counter.items(), key=lambda x: x[1], reverse=True)))
                    for token, token_counts in counter.items():
                        if num_tokens < self.max_size:
                            num_tokens += token_counts
                        else:
                            counter[self.unk_token] += token_counts
                            del counter[token]

        self.counts = dict(counts)

    def build_ngram_probs(self):
        """
        Turns the n-gram counts into probabilities of {ngram: {token: prob}}.
        """
        probs = defaultdict(dict)
        for ngram, counter in tqdm(self.counts.items(), desc="Building n-gram probabilities"):
            total = sum(counter.values())
            for token, count in counter.items():
                probs[ngram][token] = count / total

        self.probs = dict(probs)

    def calculate_perplexity(self, text: str, n: int | None = None) -> float:
        """
        Given a text, calculate the perplexity of the text based on the n-gram model. When `n` is given
        it will use that n, otherwise it will use the n that was used to build the model. The `n` can be different
        from the one used to build the model if `include_smaller_ngrams` was set to True when building the model.

        :param text: The text to calculate the perplexity of.
        :param n: The n to use for the perplexity calculation. If None, it will use the n used to build the model.
        :return: The perplexity of the text.
        :raises ValueError: If `n` is not between 1 and the n used to build the model, or between 1 and the n used to
        build the model when `include_smaller_ngrams` was set to True.
        """
        if n is not None:
            if n > self.n or n < 1 or (self.include_smaller_ngrams and n < self.n - 1):
                raise ValueError(
                    f"'n' must be between 1 and {self.n} when include_smaller_ngrams is False, "
                    f" or between 1 and {self.n} when include_smaller_ngrams is True."
                )

        n = n or self.n
        tokens = text.split() + [self.eos_token]
        log_prob = 0
        for token_idx, token in enumerate(tokens):
            ngram = tokens[max(0, token_idx - n) : token_idx]
            ngram = [self.unk_token] * (n - 1 - len(ngram)) + ngram
            log_prob += np.log(
                self.probs[tuple(ngram)].get(token, 1e-100)
            )  # Small number in case the token is unknown

        return np.exp(-log_prob / len(tokens))

    def to_json(self, fname: str):
        """
        Save the n-gram model to a JSON file, including all of its attributes except for its 'lines' for efficiency.
        :param fname: The filename to save the model to.
        """
        data = asdict(self)
        data.pop("texts", None)
        with open(fname, "w", encoding="utf-8") as fhout:
            fhout.write(json.dumps(data))

    @classmethod
    def from_json(cls, fname: str) -> "NgramLM":
        """
        Load an n-gram model from a JSON file. This will fully initialize the model but will not include the 'lines'.
        :param fname: The filename to load the model from.
        :return: An initialized NgramLM object.
        """
        with open(fname, encoding="utf-8") as fhin:
            data = json.load(fhin)
        return cls(**data)

    def to_pickle(self, fname: str):
        """
        Save the n-gram model to a pickle file, including all of its attributes except for its 'lines' for efficiency.
        :param fname: The filename to save the model to.
        """
        data = asdict(self)
        data.pop("texts", None)
        with open(fname, "wb") as fhout:
            pickle.dump(self, fhout)

    @classmethod
    def from_pickle(cls, fname: str) -> "NgramLM":
        """
        Load an n-gram model from a pickle file. This will fully initialize the model but will not include the 'lines'.
        :param fname: The filename to load the model from.
        :return: An initialized NgramLM object.
        """
        with open(fname, "rb") as fhin:
            data = pickle.load(fhin)
        return cls(**data)
