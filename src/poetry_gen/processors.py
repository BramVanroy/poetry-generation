import random
import string

import torch
from poetry_gen.utils import naive_count_syllables
from transformers import LogitsProcessor, PreTrainedTokenizer, StoppingCriteria


class RhymeLogitsProcessor(LogitsProcessor):
    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        suggested_rhyme_word: str,
        rhyme_every: int = 7,
        verbose: bool = False,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.tokenizer = tokenizer
        self.suggested_rhyme_word = suggested_rhyme_word
        self.rhyme_every = rhyme_every
        self.verbose = verbose

        self.rhyme_ids = self.tokenizer.encode(suggested_rhyme_word, return_tensors="pt")
        self.rhyme_start = self.rhyme_every - naive_count_syllables(self.suggested_rhyme_word)[1]

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor):
        """
        TODO: make sure that we can't start with a punctuation mark and that the text can't contain newlines
        """
        if input_ids.size(0) != 1:
            raise ValueError("Only batch_size=1 is supported for now")

        input_ids = input_ids[0].tolist()
        text = self.tokenizer.decode(input_ids)
        num_syllables = naive_count_syllables(text)[1]

        if num_syllables >= self.rhyme_start:
            # Force add the whole word by adding new dimensions to the score, and setting the scores for its
            # subword units to +inf
            print(scores.size())
            empty_tensor = torch.zeros(
                self.rhyme_ids.size(0), scores.size(1), dtype=scores.dtype, device=scores.device
            )
            for idx in self.rhyme_ids:
                empty_tensor[:, idx] = 100.0
            print(empty_tensor.size())
            scores = torch.cat([scores, empty_tensor], dim=0)
            print(scores.size())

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
