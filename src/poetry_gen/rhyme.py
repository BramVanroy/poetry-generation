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
        f_word2rhyme: str | PathLike,
        f_rhyme2word: str | PathLike,
        rhyme_every: int = 7,
        rhyme_scheme: str = "AABB",
        verbose: bool = False,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.tokenizer = tokenizer
        self.rhyme_every = rhyme_every
        self.rhyme_scheme = rhyme_scheme
        self.verbose = verbose

        self.word2rhyme = pickle.loads(Path(f_word2rhyme).read_bytes())
        self.rhyme2word = pickle.loads(Path(f_rhyme2word).read_bytes())

        self.rhymes = {}
        self.last_rhyme_pos = 0
        self.line_idx = 0

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor):
        """
        TODO: because we do not generate syllables but subword units, we will sometimes miss the exact syllable count
        multiple and will need to adjust the rhyme index accordingly. So probably revise so that,
        at least in a first version the rhyme is recalculated at every step
        TODO: let's start with batch_size=1 for simplicity.
        TODO: make sure that we can't start with a punctuation mark
        TODO: use Phyme? (https://github.com/emo-eth/Phyme/tree/master)
        """
        if input_ids.size(0) != 1:
            raise ValueError("Only batch_size=1 is supported for now")

        input_ids = input_ids[0].tolist()
        text = self.tokenizer.decode(input_ids)
        last_word = text.split()[-1]
        # remove punctuation
        last_word = last_word.strip(".,!?\"'`-:;()[]{}<>").lower().strip()
        num_syllables = count_syllables(text)[0]

        # If we have exceeded rhyme scheme, force EOS
        # TODO: will need to improve this for clean-up because we're now already far after the latest rhyme
        try:
            rhyme_letter = self.rhyme_scheme[self.line_idx]
        except IndexError:
            scores[:, self.tokenizer.eos_token_id] += 200
            return scores
        rhyme_exists = rhyme_letter in self.rhymes

        # Rhyme does not exist yet, so register it
        # Only do so when we're at the position of a rhyme (exact position)
        # but sometimes we miss the exact position with longer subword units that are across the syllable boundaries
        if not rhyme_exists and num_syllables - self.last_rhyme_pos >= self.rhyme_every:
            try:
                # Only take the final coda of the word
                # TODO: maybe we want to join the tuple for a bigger rhyming coda?
                self.rhymes[rhyme_letter] = self.word2rhyme[last_word]
            except KeyError:
                # If the word is not in the dictionary, return all but the last token to sample anew
                print("WORD NOT FOUND", last_word)
                return scores[:, :-2]
            else:
                self.last_rhyme_pos = num_syllables
                self.line_idx += 1

            print("FOUND NEW RHYME", f"LINE {self.line_idx}", self.rhymes[rhyme_letter], last_word)
        # Try to rhyme when we know what to rhyme with in a position that we have to rhyme
        elif rhyme_exists and num_syllables - self.last_rhyme_pos >= self.rhyme_every - 1:
            self.last_rhyme_pos = num_syllables
            self.line_idx += 1
            rhyme_with = self.rhymes[rhyme_letter]
            rhyming_tokens = self.rhyme2word[rhyme_with[-1]]
            print("TRYING TO RHYME", f"LINE {self.line_idx}", rhyme_with, rhyming_tokens)
            # TODO: implement tokens selection. Should we generate subword tokens for the tokens that rhyme and then
            # TODO: make sure that the first syllable is not the same as rhyme_with[0]
            # increase their scores?
            # scores[0, rhyme_suffix_tokens] += 100.0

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
