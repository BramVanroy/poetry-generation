import string

import torch
from poetry_gen.utils import naive_count_syllables
from transformers import LogitsProcessor, PreTrainedTokenizer, StoppingCriteria


class RhymeLogitsProcessor(LogitsProcessor):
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

        try:
            # Only works for GPT2-like tokenizers
            self.ids_start_with_punct = torch.LongTensor(
                [
                    token_id
                    for token, token_id in self.tokenizer.vocab.items()
                    if token.lstrip("Ġ").startswith(tuple(string.punctuation))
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


class RhymeLineStopper(StoppingCriteria):
    """
    Stopping criteria for the rhyme model. Stops when the line has reached or exceeded the desired number of syllables.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        prompt_length: int,
        rhyme_every: int = 7,
        *args,
        **kwargs,
    ):
        """
        Constructs the RhymeLineStopper StoppingCriteria.

        :param tokenizer: pretrained tokenizer
        :param prompt_length: length of the prompt (i.e. the poem up to this poem) as measured by no. subword tokens
        :param rhyme_every: number of syllables after which to stop
        :param args: args to pass to the superclass
        :param kwargs: kwargs to pass to the superclass
        """
        super().__init__(*args, **kwargs)

        self.tokenizer = tokenizer
        self.prompt_length = prompt_length
        self.rhyme_every = rhyme_every

    def __call__(self, input_ids: torch.LongTensor, *args, **kwargs):
        text = self.tokenizer.decode(input_ids[0][self.prompt_length :]).strip()
        num_syllables = naive_count_syllables(text)[1]
        do_stop = num_syllables >= self.rhyme_every

        return do_stop
