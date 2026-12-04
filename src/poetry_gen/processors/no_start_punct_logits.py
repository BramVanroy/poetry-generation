import string

import torch
from transformers import LogitsProcessor, PreTrainedTokenizer


class NoStartPunctLogits(LogitsProcessor):
    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        prompt_length: int,
        prefix_space="Ġ",  # GPT2-like tokenizers use this prefix for subword tokens
        require_word_start: bool = False,
        *args,
        **kwargs,
    ):
        """Initialize the processor, which prevents the first generated token after the prompt from starting with
        punctuation. With `require_word_start`, it must also start a new word, so that a line cannot continue the last
        word of the prompt.

        Args:
            tokenizer: Pretrained tokenizer. Must have a `vocab` attribute.
            prompt_length: Length of the prompt (i.e. the poem up to this poem) as measured by no. subword tokens.
            prefix_space (str): Prefix that the tokenizer puts on tokens that start a word. It is stripped before checking
                whether a token starts with punctuation.
            require_word_start: Whether the first generated token must start with `prefix_space`.
            *args (Any): Additional args to pass to the superclass.
            **kwargs (Any): Additional kwargs to pass to the superclass.

        Raises:
            ValueError: If the vocabulary of the tokenizer cannot be read, i.e. it is not GPT2-like.
        """
        super().__init__(*args, **kwargs)
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length
        self.prefix_space = prefix_space

        try:
            # Only works for GPT2-like tokenizers
            self.ids_start_with_punct = torch.LongTensor(
                [
                    token_id
                    for token, token_id in self.tokenizer.vocab.items()
                    if token.lstrip(self.prefix_space).startswith(tuple(string.punctuation))
                    or (require_word_start and not token.startswith(self.prefix_space))
                ]
            )
        except Exception as err:
            raise ValueError("Currently only GPT2-like tokenizers are supported that have a vocab attribute") from err

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor):
        # If this is the first token that is being generated after the prompt, make sure that we won't generate
        # any tokens that start with punctuation
        if input_ids.size(1) - self.prompt_length == 0:
            scores[:, self.ids_start_with_punct] = -torch.inf
        return scores
