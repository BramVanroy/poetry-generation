import string

import torch
from transformers import LogitsProcessor, PreTrainedTokenizer


class NoStartPunctLogits(LogitsProcessor):
    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        prompt_length: int,
        rhyme_every: int = 7,
        verbose: bool = False,
        *args,
        **kwargs,
    ):
        """
        :param tokenizer: pretrained tokenizer
        :param prompt_length: length of the prompt (i.e. the poem up to this poem) as measured by no. subword tokens
        :param rhyme_every: number of syllables after which to stop
        """
        super().__init__(*args, **kwargs)
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length
        self.rhyme_every = rhyme_every
        self.verbose = verbose
        self.prefix_space = "Ġ"  # GPT2-like tokenizers use this prefix for subword tokens

        try:
            # Only works for GPT2-like tokenizers
            self.ids_start_with_punct = torch.LongTensor(
                [
                    token_id
                    for token, token_id in self.tokenizer.vocab.items()
                    if token.lstrip(self.prefix_space).startswith(tuple(string.punctuation))
                ]
            )
        except Exception:
            raise ValueError("Currently only GPT2-like tokenizers are supported that have a vocab attribute")

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor):
        # If this is the first token that is being generated after the prompt, make sure that we won't generate
        # any tokens that start with punctiation
        if input_ids.size(1) - self.prompt_length == 0:
            scores[:, self.ids_start_with_punct] = -torch.inf
        return scores
