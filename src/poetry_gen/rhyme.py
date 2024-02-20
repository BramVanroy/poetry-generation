import pickle
from os import PathLike
from pathlib import Path

import torch
from poetry_gen.utils import count_syllables
from transformers import LogitsProcessor, PreTrainedTokenizer, StoppingCriteria


class RhymeLogitsProcessor(LogitsProcessor):
    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        suggested_rhyme_words: list[str],
        rhyme_every: int = 7,
        verbose: bool = False,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.tokenizer = tokenizer
        self.suggested_rhyme_words = suggested_rhyme_words
        # TODO: build all options in terms of their syllable count and subword units
        # so that we know wihch options can be used at which stage
        # TODO: implement logic that determines which of the suggested_rhyme_words works best
        self.rhyme_every = rhyme_every
        self.verbose = verbose

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor):
        """
        TODO: because we do not generate syllables but subword units, we will sometimes miss the exact syllable count
        multiple and will need to adjust the rhyme index accordingly. So probably revise so that,
        at least in a first version the rhyme is recalculated at every step
        TODO: let's start with batch_size=1 for simplicity.
        TODO: make sure that we can't start with a punctuation mark
        """
        if input_ids.size(0) != 1:
            raise ValueError("Only batch_size=1 is supported for now")

        input_ids = input_ids[0].tolist()
        text = self.tokenizer.decode(input_ids)
        last_word = text.split()[-1]
        # remove punctuation
        last_word = last_word.strip(".,!?\"'`-:;()[]{}<>").lower().strip()
        num_syllables = count_syllables(text)[0]

        # TODO implement logic that determines which of the suggested_rhyme_words works best

        return scores


class RhymeLineStopper(StoppingCriteria):
    """
    Stopping criteria for the rhyme model. Stops when the line has reached or exceeded the desired number of syllables.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        line_idx: int,
        prompt_length: int,
        rhyme_every: int = 7,
        verbose: bool = False,
        *args,
        **kwargs,
    ):
        """
        Constructs the RhymeLineStopper StoppingCriteria.

        :param tokenizer: pretrained tokenizer
        :param line_idx: index of the current line
        :param prompt_length: length of the prompt (i.e. the poem up to this poem) as measured by no. subword tokens
        :param rhyme_every: number of syllables after which to stop
        :param verbose: whether to print out the syllable count and whether the line is stopped
        :param args: args to pass to the superclass
        :param kwargs: kwargs to pass to the superclass
        """
        super().__init__(*args, **kwargs)

        self.tokenizer = tokenizer
        self.line_idx = line_idx
        self.prompt_length = prompt_length
        self.rhyme_every = rhyme_every
        self.verbose = verbose

    def __call__(self, input_ids: torch.LongTensor, *args, **kwargs):
        if input_ids.size(0) != 1:
            raise ValueError("Only batch_size=1 is supported for now")

        text = self.tokenizer.decode(input_ids[0][self.prompt_length :]).strip()
        num_syllables = count_syllables(text)[0]
        do_stop = num_syllables >= self.rhyme_every

        if self.verbose:
            print(
                f"L. {self.line_idx + 1}.{self.line_idx + 1} - {text} - {num_syllables} syllables,"
                f" which is {'gte' if do_stop else 'lt'} {self.rhyme_every}."
                f" So stopping: {do_stop}"
            )

        return do_stop
