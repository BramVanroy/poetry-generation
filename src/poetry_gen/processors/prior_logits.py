import gzip
import json
from os import PathLike

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, LogitsProcessor, PreTrainedTokenizer


class InfusePriorLogits(LogitsProcessor):
    def __init__(
        self,
        prior: torch.Tensor,
        tokenizer_or_name: str | PreTrainedTokenizer,
        entropy_threshold: float = 2.7,
        verbose: bool = False,
    ):
        """A logitsprocessor that infuses a given prior of the vocabulary into the logits when the entropy is
        at or above a certain threshold. At lower entropy the logits stay the same.

        TODO: entropy_threshold is a hyperparameter that should be tuned for a given model

        Args:
            prior: A tensor of shape (vocab_size,) containing the prior probabilities for each token in the vocabulary.
            tokenizer_or_name: The tokenizer or the name of the tokenizer to use.
            entropy_threshold: The threshold for the entropy of the token probabilities. If the entropy (in nats) is at
                or above this threshold, the prior will be infused.
            verbose: If True, print a message when the prior is infused.
        """
        self.tokenizer = (
            AutoTokenizer.from_pretrained(tokenizer_or_name)
            if isinstance(tokenizer_or_name, str)
            else tokenizer_or_name
        )
        self.prior_log = prior.log()

        self.entropy_threshold = entropy_threshold
        self.verbose = verbose

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor):
        self.prior_log = self.prior_log.to(input_ids.device)

        probs = F.softmax(scores, dim=-1)
        log_probs = torch.log(probs + 1e-24)  # Adding a small value to prevent log(0)
        # Calculate entropy
        entropy = -(probs * log_probs).sum(dim=-1, keepdim=True)
        # Adjust scores by adding the prior log
        adjusted_scores = scores + self.prior_log
        # Low entropy means that the model is sure of the next word, so a change would hurt fluency.
        # High entropy means that many words fit, so the topic can decide between them.
        adjusted_scores = torch.where(entropy < self.entropy_threshold, scores, adjusted_scores)

        if self.verbose and adjusted_scores.ne(scores).any():
            print("Infused prior because the entropy is at or above the threshold")

        return adjusted_scores

    @classmethod
    def from_nmf(
        cls,
        nmf_file: str | PathLike,
        tokenizer_or_name: str | PreTrainedTokenizer,
        topic: str,
        vocab_size: int | None = None,
        entropy_threshold: float = 2.7,
        floor: float = 1e-5,
        verbose: bool = False,
    ):
        """Build an InfusePriorLogits processor from a Non-negative Matrix Factorization (NMF) file. This file must
        contain the NMF matrix and the vocabulary used to build it.

        The topic is a word from the vocabulary for which the prior is to be infused. The prior will automatically
        be extracted from the NMF, i.e. the column for which the given topic has the highest occurrence. The topic
        must be in the vocabulary. For compatibility with the subword tokenization, the vocabulary will be tokenized
        with the tokenizer, with and without a leading space. A token gets the mean prior of the words that start
        with it. Every word, and every token that starts no word, gets at least the prior `floor`, so that the
        prior favours topic words without blocking other tokens.

        Args:
            nmf_file: The path to the NMF file. Must be a gzipped JSON file that contains `nmf` (list of lists) and
                `vocab` (list of words) keys.
            tokenizer_or_name: The tokenizer or the name of the tokenizer to use.
            topic: The word from the vocabulary for which the prior is to be infused.
            vocab_size: Size of the model vocabulary, which is the length of the prior. If None, it is derived from
                the tokenizer.
            entropy_threshold: The threshold for the entropy of the token probabilities. If the entropy (in nats) is at
                or above this threshold, the prior will be infused.
            floor: Lowest prior of a word or token.
            verbose: If True, print a message when the prior is infused.

        Returns:
            processor (InfusePriorLogits): The processor with the prior of the topic.

        Raises:
            KeyError: If the NMF file lacks the `vocab` or `nmf` key.
            ValueError: If the vocabulary length differs from the number of NMF rows, if the topic is not in the
                vocabulary, or if the tokenizer vocabulary size exceeds 1,000,000.
        """
        with gzip.open(nmf_file, "rt", encoding="utf-8") as fhin:
            nmf_data = json.load(fhin)

        try:
            vocab = nmf_data["vocab"]
            nmf = torch.tensor(nmf_data["nmf"])
        except KeyError as err:
            raise KeyError("The NMF file does not contain the expected keys 'vocab' and 'nmf'.") from err

        if len(vocab) != nmf.size(0):
            raise ValueError(
                "The vocabulary and the NMF matrix do not have the same number of rows. The first dimension of the"
                " NMF matrix is expected to be the same as the length of the vocabulary."
            )

        try:
            word_idx = vocab.index(topic)
        except ValueError as err:
            raise ValueError(
                f"The topic '{topic}' is not in the vocabulary. Supported topics are: {', '.join(vocab)}"
            ) from err

        # Get the prior for the topic, i.e. the column (topic) for which the given word (row) is most prominent
        topic_idx = nmf[word_idx].argmax().item()
        # Extract only the topic column
        full_word_prior = torch.FloatTensor(nmf[:, topic_idx])

        tokenizer: PreTrainedTokenizer = (
            AutoTokenizer.from_pretrained(tokenizer_or_name)
            if isinstance(tokenizer_or_name, str)
            else tokenizer_or_name
        )

        if vocab_size is not None:
            tokenizer_vocab_len = vocab_size
        elif hasattr(tokenizer, "vocab_size"):
            # If the tokenizer has a vocab size, we can use it
            tokenizer_vocab_len = tokenizer.vocab_size
        elif hasattr(tokenizer, "config") and hasattr(tokenizer.config, "vocab_size"):
            # If the tokenizer has a config with a vocab size, we can use it
            tokenizer_vocab_len = tokenizer.config.vocab_size
        else:
            tokenizer_vocab_len = len(tokenizer)

        if verbose:
            print(f"Tokenizer vocab length: {tokenizer_vocab_len}")

        if tokenizer_vocab_len > 1_000_000:
            raise ValueError(
                "The tokenizer has a vocabulary size of more than 1,000,000 tokens. This likely means it is a tokenizer"
                " with an undefined vocabulary size, so the vocab length must be derived from the model config."
                " This is currently not implemented."
            )

        full_word_prior = full_word_prior.clamp(min=floor)
        prior_sum = torch.zeros(tokenizer_vocab_len, dtype=torch.float32)
        num_words = torch.zeros(tokenizer_vocab_len, dtype=torch.float32)
        for idx, word in enumerate(vocab):
            for token_id in {tokenizer.encode(text, add_special_tokens=False)[0] for text in (word, f" {word}")}:
                prior_sum[token_id] += full_word_prior[idx]
                num_words[token_id] += 1
        subword_prior = torch.where(num_words > 0, prior_sum / num_words.clamp(min=1), floor)

        return cls(
            subword_prior,
            tokenizer_or_name=tokenizer,
            entropy_threshold=entropy_threshold,
            verbose=verbose,
        )
