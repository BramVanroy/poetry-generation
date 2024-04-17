import pickle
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
        device: torch.device | str | int = None,
        verbose: bool = False,
    ):
        """
        A logitsprocessor that infuses a given prior of the vocabulary into the logits when the entropy is
        below a certain threshold.

        TODO: entropy_threshold is a hyperparameter that should be tuned for a given model
        """
        device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.prior = prior.to(device)
        self.tokenizer = (
            AutoTokenizer.from_pretrained(tokenizer_or_name)
            if isinstance(tokenizer_or_name, str)
            else tokenizer_or_name
        )
        self.prior_log = self.prior.log()

        self.entropy_threshold = entropy_threshold
        self.verbose = verbose

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor):
        self.prior_log = self.prior_log.to(input_ids.device)

        decoded = self.tokenizer.decode(input_ids[0])
        probs = F.softmax(scores, dim=-1)
        log_probs = torch.log(probs + 1e-20)  # Adding a small value to prevent log(0)
        # Calculate entropy
        entropy = -(probs * log_probs).sum(dim=-1, keepdim=True)
        # Adjust scores by adding the prior log
        adjusted_scores = scores + self.prior_log
        # Use the adjusted scores where entropy is below the threshold
        adjusted_scores = torch.where(entropy < self.entropy_threshold, scores, adjusted_scores)

        if self.verbose and adjusted_scores.ne(scores).any():
            print("Infused prior due to high entropy")

        return adjusted_scores

    @classmethod
    def from_nmf(
        cls,
        nmf_file: str | PathLike,
        tokenizer_or_name: str | PreTrainedTokenizer,
        topic: str,
        entropy_threshold: float = 2.7,
        device: torch.device | str | int = None,
        verbose: bool = False,
    ):
        """
        Create a prior from a NMF model.
        """
        with open(nmf_file, "rb") as fhin:
            nmf_data = pickle.load(fhin)

        try:
            vocab = nmf_data["vocab"]
            nmf = torch.tensor(nmf_data["nmf"])
        except KeyError:
            raise KeyError("The NMF file does not contain the expected keys 'vocab' and 'nmf'.")

        try:
            word_idx = vocab.index(topic)
        except ValueError:
            raise ValueError(f"The topic '{topic}' is not in the vocabulary. Supported topics are: {', '.join(vocab)}")

        # Get the prior for the topic, i.e. the column (topic) for which the given word (row) is most prominent
        topic_idx = nmf[word_idx].argmax().item()
        # Extract only the topic column
        full_word_prior = torch.FloatTensor(nmf[:, topic_idx])

        tokenizer: PreTrainedTokenizer = (
            AutoTokenizer.from_pretrained(tokenizer_or_name)
            if isinstance(tokenizer_or_name, str)
            else tokenizer_or_name
        )
        tokenizer_vocab_len = len(tokenizer)

        if tokenizer_vocab_len > 130_000:
            raise ValueError(
                "The tokenizer has a vocabulary size of more than 130,000 tokens. This likely means it is a tokenizer"
                " with an undefined vocabulary size, so the vocab length must be derived from the model config."
                " This is currently not implemented."
            )

        # Create a prior for each FIRST subword of the vocabulary
        subword_prior = torch.zeros(tokenizer_vocab_len, dtype=torch.float32)
        for idx, word in enumerate(vocab):
            # Note that this may override the prior for the same subword, so we only use the last one...
            first_token_id = tokenizer.encode(word, add_special_tokens=False)[0]
            # print(first_token_id, tokenizer.decode([first_token_id]))
            subword_prior[first_token_id] = full_word_prior[idx]

            first_token_id_space = tokenizer.encode(f" {word}", add_special_tokens=False)[0]
            subword_prior[first_token_id_space] = full_word_prior[idx]

        return cls(
            subword_prior,
            tokenizer_or_name=tokenizer,
            entropy_threshold=entropy_threshold,
            device=device,
            verbose=verbose,
        )
